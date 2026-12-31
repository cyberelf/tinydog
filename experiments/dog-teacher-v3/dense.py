"""A five-view detector on the 250 ms grid. The context never exceeds +/- 500 ms."""

import sys
import time
from itertools import pairwise

import mlx.core as mx
import numpy as np
from mlx import nn

from conv import aggregate, bce, infer, schedule, setup
from data import load, write
from metrics import choose, desc, objective
from prior import index_neighbours, names, normalize
from train import M

RUNS = {"denseA": (642, 1, True), "denseB": (1907, 2, False)}


class Dense(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.proj = nn.Linear(3072, 128)
        self.norm = nn.LayerNorm(128)
        self.draw = nn.Dropout(0.38)
        self.c = nn.Linear(128, 128)
        self.other = nn.Linear(128, 128, bias=False)
        self.mid = nn.Linear(128, 128)
        self.mix = nn.Conv1d(128, 128, 3, padding=1)
        self.post = nn.LayerNorm(128)
        self.out = nn.Linear(128, steps)
        self.drop = nn.Dropout(0.26)

    def __call__(self, x):
        h = nn.silu(self.norm(self.proj(self.draw(x))))
        a, b, c, d, e = [h[:, i] for i in range(5)]
        odd = self.c(c) + self.other(mx.concatenate([a[:, 3:], e[:, :3]], axis=1))
        even = mx.concatenate(
            [b[:, 1:3], (b[:, 3:] + d[:, :3]) * 0.5, d[:, 3:5]], axis=1
        )
        even = self.mid(even)
        interleave = mx.stack([even[:, :6], odd], axis=2).reshape(len(x), 12, 128)
        f = mx.concatenate([interleave, even[:, 6:]], axis=1)
        r = f + self.mix(self.drop(f))
        return self.out(self.drop(nn.silu(self.post(r)))).reshape(x.shape[0], -1)


def net(name):
    return Dense(RUNS[name][1])


def grid(paths):
    # Index 2i = ordinary window and 2i+1 = following half-hop. Invalid slots map to -1.
    p, i, n = index_neighbours(paths).T
    start = 2 * i
    even = np.column_stack(
        [2 * p, 2 * p + 1, start, np.where(n >= 0, start + 1, -1), 2 * n]
    )
    odd = np.column_stack(
        [2 * p + 1, start, start + 1, 2 * n, np.where(n >= 0, even[n, 3], -1)]
    )
    both = np.stack([even, odd], 1).reshape(-1, 5)
    both[both < 0] = -1
    return both


def pair(x, q, mu, scale):
    z = np.empty((2 * len(x) + 1, 6, 3072), "f")
    z[:-1:2] = normalize(x, mu, scale)
    z[1:-1:2] = normalize(q, mu, scale)
    z[-1] = 0
    return z


def labels(time, steps):
    # 13 centers at 0,80,...,960 ms. The final slot also covers the short tail.
    cuts = np.r_[0, np.arange(4, 96, 8), 100]
    parts = [
        t
        for a, b in pairwise(cuts)
        for t in np.array_split(time[:, a:b], steps, axis=1)
    ]
    return np.column_stack(
        [time.max(1)] + [0.55 * p.max(1) + 0.45 * p.mean(1) for p in parts]
    ).astype("f")


def run(name, epochs=8):
    seed, steps, augment = RUNS[name]
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    with np.load(M / "beats.npz") as norm:
        mu, scale = norm["mean"], norm["scale"]

    def feats(split):
        return pair(load(split, "beats"), load(split, "quarter"), mu, scale)

    train = feats("train")
    n = (len(train) - 1) // 2
    bg = feats("bg")
    b = (len(bg) - 1) // 2
    x = np.concatenate([train[:-1], bg])
    del train, bg
    path = np.r_[names("train"), np.repeat(np.arange(b // 9).astype(str), 9)]
    mapping = grid(path)
    tm = np.pad(load("train", "time"), ((0, b), (0, 0)))
    shifted = np.column_stack([tm[:, 25:], np.roll(tm, -1, axis=0)[:, 50:75]])
    u = labels(np.stack([tm, shifted], axis=1).reshape(-1, 100), steps)
    normal = 2 * np.arange(n)
    quarter = normal[mapping[normal, 3] >= 0] + 1
    samples = np.r_[normal, quarter] if augment else normal
    val = feats("valid")
    vmap = grid(names("valid"))[::2]
    y = load("valid", "time").max(1)
    m = net(name)

    def loss(m, x, t):
        z = m(x)
        return bce(aggregate(z), t[:, 0]) + 0.92 * bce(z, t[:, 1:])

    opt, step = setup(m, loss, 0.035)
    best = -1
    tic = time.time()
    history = []
    for ep in range(epochs):
        m.train()
        opt.learning_rate = schedule(ep, epochs, 0.0016)
        order = rng.permutation(samples)[:n]
        for j in range(0, n - 79, 80):
            ids = np.r_[order[j : j + 80], 2 * rng.integers(n, n + b, size=16)]
            t = u[ids]
            v = x[mapping[ids]]
            if rng.random() < 0.5:
                v = v[:, ::-1, ::-1]
                t[:, 1:] = t[:, 1:][:, ::-1].copy()
            step(v, t)
        out = np.concatenate(
            [infer(m, val[vmap[j : j + 96]]) for j in range(0, len(y), 96)]
        )
        stats = choose(aggregate(out), y)
        score = objective(stats)
        history.append(dict(epoch=ep + 1, score=score, **stats))
        if score > best:
            m.save_weights(str(M / (name + ".safetensors")))
            best = score
        print(
            name,
            ep + 1,
            desc(stats),
            "best",
            round(best, 5),
            "sec",
            round(time.time() - tic, 1),
            flush=True,
        )
        write(name + "_learning.json", history)


if __name__ == "__main__":
    for name in sys.argv[1:] or RUNS:
        run(name)
