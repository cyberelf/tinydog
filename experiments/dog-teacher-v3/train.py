"""Strong supervision at 24 or 6 bins. Only train and validation are opened here."""

import sys
import time

import mlx.core as mx
import numpy as np
from mlx import nn

from conv import aggregate, bce, infer, schedule, setup
from data import ROOT, load, write
from metrics import choose, desc, objective
from prior import fit_norm, index_neighbours, names, normalize

M = ROOT / "models"
# mode, substeps per BEATs patch, seed, frame loss weight, background samples per minibatch
RUNS = {
    "alignA": ("aligned", 4, 793, 1.0, 16),
    "alignB": ("aligned", 1, 3122, 0.75, 16),
    "soloA": ("single", 4, 1153, 1.0, 16),
    "soloB": ("single", 1, 7027, 0.9, 16),
    "alignBase": ("aligned", 4, 793, 1.0, 0),
    "longA": ("long", 4, 217, 1.0, 16),
    "longB": ("long", 1, 993, 0.75, 16),
    "longC": ("long", 4, 9401, 1.2, 16),
    "longD": ("long", 2, 6310, 1.0, 16),
}


class Detector(nn.Module):
    def __init__(self, mode, steps):
        super().__init__()
        self.mode = mode
        self.ip = nn.Linear(3072, 160)
        self.ln = nn.LayerNorm(160)
        self.in_drop = nn.Dropout(0.36)
        self.centre = nn.Linear(160, 128)
        if mode == "aligned":
            self.side = nn.Linear(160, 128, bias=False)
            self.inter = nn.Linear(160, 128, bias=False)
        self.mix = nn.Conv1d(160, 128, 3, padding=1)
        self.n2 = nn.LayerNorm(128)
        self.drop = nn.Dropout(0.27)
        self.out = nn.Linear(128, steps)

    def __call__(self, x, wide=False):
        h = nn.silu(self.ln(self.ip(self.in_drop(x))))
        if self.mode == "aligned":
            c = h[:, 1]
            a = mx.concatenate([h[:, 0, 3:], h[:, 2, :3]], axis=1)
            s = self.side(a) + self.inter(self.drop(c * a))
        else:
            c = h
            s = 0
        z = self.mix(self.drop(c)) + self.centre(c) + s
        if self.mode == "long" and not wide:
            z = z[:, 3:9]
        return self.out(self.drop(nn.silu(self.n2(z)))).reshape(x.shape[0], -1)


def targets(t, bins):
    cut = np.rint(np.linspace(0, t.shape[1], bins + 1)).astype(int)
    parts = np.split(t, cut[1:-1], axis=1)
    return np.column_stack(
        [t.max(1)] + [0.6 * p.mean(1) + 0.4 * p.max(1) for p in parts]
    ).astype("f")


def get(name):
    return Detector(*RUNS[name][:2])


def fit(name, epochs=9):
    mode, steps, seed, frame_weight, extras = RUNS[name]
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    field = "long" if mode == "long" else "beats"
    arr = load("train", field)
    mu, sigma = fit_norm(arr)
    np.savez(M / (field + ".npz"), mean=mu, scale=sigma)
    x = normalize(arr, mu, sigma)
    val = normalize(load("valid", field), mu, sigma)
    n = len(x)
    u = targets(load("train", "time"), 6 * steps)
    y = load("valid", "time").max(1)
    if extras:
        bg = normalize(load("bg", field), mu, sigma)
        x = np.concatenate([x, bg])
        u = np.pad(u, ((0, len(bg)), (0, 0)))
    wide = name in ("longC", "longD")
    if wide:
        # Supplemental supervision for the 480 ms flanks. No labels from another file.
        p, _c, f = index_neighbours(names("train")).T
        time_bins = load("train", "time")
        left = time_bins[p, 2:50] * (p >= 0)[:, None]
        right = time_bins[f, 50:98] * (f >= 0)[:, None]
        u = np.column_stack(
            [
                u[:, 0],
                np.pad(targets(left, 3 * steps)[:, 1:], ((0, len(bg)), (0, 0))),
                u[:, 1:],
                np.pad(targets(right, 3 * steps)[:, 1:], ((0, len(bg)), (0, 0))),
            ]
        )
    index = np.arange(len(x))
    if mode == "aligned":
        paths = names("train")
        if extras:
            paths = np.r_[paths, np.repeat(np.arange(len(bg) // 9).astype("str"), 9)]
        index = index_neighbours(paths)
        x = np.concatenate([x, np.zeros_like(x[:1])])
        val = np.concatenate([val, np.zeros_like(val[:1])])[
            index_neighbours(names("valid"))
        ]
    model = get(name)

    def loss(m, x, t):
        z = m(x, wide=wide)
        center = z[:, 3 * steps : 9 * steps] if wide else z
        return bce(aggregate(center), t[:, 0]) + frame_weight * bce(z, t[:, 1:])

    opt, step = setup(model, loss, 0.035)
    best = -1
    history = []
    tic = time.time()
    for ep in range(epochs):
        model.train()
        opt.learning_rate = schedule(ep, epochs, 0.0015)
        idx = rng.permutation(n)
        # Keep the same number of updates, and the same base examples, with and without extra noise.
        for j in range(0, n - 79, 80):
            ids = idx[j : j + 80]
            if extras:
                ids = np.r_[ids, rng.integers(n, len(u), size=extras)]
            v = x[index[ids]]
            t = u[ids]
            if rng.random() < 0.5:
                v = v[:, ::-1, ::-1] if mode == "aligned" else v[:, ::-1]
                t[:, 1:] = t[:, 1:][:, ::-1].copy()
            step(v, t)
        out = infer(model, val)
        metrics = choose(aggregate(out), y)
        score = objective(metrics)
        history.append(dict(epoch=ep + 1, score=score, **metrics))
        if score > best:
            model.save_weights(str(M / (name + ".safetensors")))
            best = score
        print(
            name,
            ep + 1,
            desc(metrics),
            "best",
            round(best, 5),
            "sec",
            round(time.time() - tic, 1),
            flush=True,
        )
        write(name + "_learning.json", history)


if __name__ == "__main__":
    M.mkdir(exist_ok=True)
    for key in sys.argv[1:] or RUNS:
        fit(key)
