"""Trainable temporal classifier above frozen BEATs features."""

import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from conv import aggregate, bce, infer, schedule, setup, targets
from data import ROOT, load, rows, write
from metrics import choose, desc, objective


def index_neighbours(names):
    # Use only real neighboring windows in the same file. -1 means no neighbor.
    i = np.arange(len(names))
    left = np.r_[-1, np.where(names[1:] == names[:-1], i[:-1], -1)]
    right = np.r_[np.where(names[1:] == names[:-1], i[1:], -1), -1]
    return np.stack([left, i, right], 1)


class Head(nn.Module):
    def __init__(self, size=3072, context=False):
        super().__init__()
        self.context = context
        self.draw = nn.Dropout(0.33)
        self.inp = nn.Linear(size, 192)
        self.norm = nn.LayerNorm(192)
        self.mix = nn.Conv1d(192, 128, 3, padding=1)
        self.centre = nn.Linear(192, 128)
        if context:
            self.past = nn.Linear(192, 128, bias=False)
            self.future = nn.Linear(192, 128, bias=False)
        self.last = nn.LayerNorm(128)
        self.drop = nn.Dropout(0.27)
        self.out = nn.Linear(128, 1)

    def __call__(self, x):
        h = nn.silu(self.norm(self.inp(self.draw(x))))
        if self.context:
            p, c, f = h[:, 0], h[:, 1], h[:, 2]
            a = self.past(p[:, 3:])
            b = self.future(f[:, :3])
            bias = mx.concatenate([a, b], axis=1)
        else:
            c = h
            bias = 0
        m = self.centre(c) + self.mix(self.drop(c)) + bias
        return self.out(self.drop(nn.silu(self.last(m))))[..., 0]


def fit_norm(a):
    x = a.reshape((-1, a.shape[-2] * a.shape[-1]))
    sample = x[::7].astype("f")
    return sample.mean(0), np.maximum(sample.std(0), 1.0e-4)


def normalize(a, mean, scale):
    x = a.reshape(len(a), a.shape[1], -1)
    return np.clip((x.astype("f") - mean) / scale, -6.0, 6.0)


def with_context(x, paths):
    index = index_neighbours(paths)
    return np.concatenate([x, np.zeros_like(x[:1])])[index]


def names(split):
    return np.array([r["path"] for r in rows(split)])


def run_train(name, seed, context, epochs=12):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    ft = "mirror" if name == "mirror" else "beats"
    a = load("train", ft)
    mean, scale = fit_norm(a)
    np.savez(
        ROOT / ("models/mirror.npz" if ft == "mirror" else "models/standardize.npz"),
        mean=mean,
        scale=scale,
    )
    x = normalize(a, mean, scale)
    val = normalize(load("valid", ft), mean, scale)
    if context:
        mapping = index_neighbours(names("train"))
        x = np.concatenate([x, np.zeros_like(x[:1])])
        val = with_context(val, names("valid"))
    else:
        mapping = np.arange(len(x))
    u = targets(load("train", "time"), 6)
    y = load("valid", "time").max(1)
    m = Head(context=context)

    def loss(m, x, t):
        z = m(x)
        return bce(aggregate(z), t[:, 0]) + 0.75 * bce(z, t[:, 1:])

    opt, run = setup(m, loss, 0.035)
    best = -1
    tic = time.time()
    history = []
    for ep in range(epochs):
        m.train()
        opt.learning_rate = schedule(ep, epochs, 0.0016)
        ix = rng.permutation(len(mapping))
        for j in range(0, len(ix) - 95, 96):
            ids = ix[j : j + 96]
            v = x[mapping[ids]]
            t = u[ids]
            if rng.random() < 0.5:
                v = v[:, ::-1, ::-1] if context else v[:, ::-1]
                t[:, 1:] = t[:, 1:][:, ::-1].copy()
            run(v, t)
        out = infer(m, val)
        metrics = choose(aggregate(out), y)
        score = objective(metrics)
        history.append(dict(epoch=ep + 1, score=score, **metrics))
        if score > best:
            m.save_weights(str(ROOT / "models" / (name + ".safetensors")))
            np.save(name + "_valid.npy", out)
            best = score
        print(
            name,
            ep + 1,
            desc(metrics),
            "best",
            round(best, 4),
            "seconds",
            round(time.time() - tic, 2),
            flush=True,
        )
        write(name + "_learning.json", history)


if __name__ == "__main__":
    if "--mirror" in sys.argv:
        run_train("mirror", 417, False)
    else:
        run_train("beats1", 417, False)
        run_train("beats2", 417, True)
