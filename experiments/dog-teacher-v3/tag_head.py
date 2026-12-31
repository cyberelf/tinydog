"""Use pretrained class logits as a low-dimensional input to a new supervised detector."""

import sys
import time

import mlx.core as mx
import numpy as np
from mlx import nn

from conv import aggregate, bce, infer, schedule, setup
from data import write
from fit3 import part_quality, targets, truth
from metrics import choose
from prior import index_neighbours
from tags import project
from third import FIT, neighbourhood, padded, paths

RUNS = {"tag1": (0, 104), "tag3": (1, 114), "tag9": (4, 124)}


class Classifier(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.neighbours = n
        self.prepare = nn.Linear(14, 64)
        self.shared = nn.Linear(64, 64)
        self.drop = nn.Dropout(0.16)
        self.mix = nn.Conv1d(64, 64, 3, padding=1)
        if n:
            self.other = nn.Linear(64, 64, bias=False)
            self.context = nn.Linear(64, 64, bias=False)
        self.norm = nn.LayerNorm(64)
        self.out = nn.Linear(64, 2)

    def __call__(self, x):
        n = self.neighbours
        h = nn.silu(self.prepare(x))
        c = h[:, n]
        z = self.shared(c) + self.mix(self.drop(c))
        if n:
            a = mx.concatenate([h[:, n - 1, 3:], h[:, n + 1, :3]], axis=1)
            z = z + self.other(a) + self.context(h.mean((1, 2)))[:, None, :]
        return self.out(self.drop(nn.silu(self.norm(z)))).reshape(x.shape[0], -1)


def mapping(n, p):
    ix = index_neighbours(p)
    if n == 4:
        return neighbourhood(ix)
    if n == 0:
        return ix[:, 1:2]
    return ix


def transform(a):
    with np.load(FIT / "tags_norm.npz") as f:
        return np.clip((a - f["mean"]) / f["scale"], -5, 5).astype("f")


def score(keys, a, p):
    if not keys:
        return {}
    x = padded(transform(project(a)))
    z = {}
    for k in keys:
        n = RUNS[k][0]
        m = Classifier(n)
        m.load_weights(str(FIT / (k + ".safetensors")))
        z[k] = aggregate(infer(m, x[mapping(n, p)]))
    return z


def fit(key):
    n, seed = RUNS[key]
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    keys = ["train", "room", "extra", "mix", "cats", "bg"]
    zz = [np.load(k + "_audioset.npy") for k in keys]
    all_ = np.concatenate(zz)
    if not (FIT / "tags_norm.npz").exists():
        tmp = all_.reshape(-1, 14).astype("float64")
        np.savez(
            FIT / "tags_norm.npz",
            mean=tmp.mean(0).astype("f"),
            scale=tmp.std(0).astype("f"),
        )
    x = padded(transform(all_))
    ix = []
    parts = []
    offset = 0
    for s, q in zip(keys, zz):
        block = mapping(n, paths(s))
        block[block >= 0] += offset
        ix.append(block)
        parts.append(np.arange(len(q)) + offset)
        offset += len(q)
    index = np.concatenate(ix)
    u = targets(np.concatenate([truth(k)[:, 0:1] for k in keys]), 12)[:, 0]
    val = {}
    for s in ["cal", "valid"]:
        f = transform(np.load(s + "_audioset.npy"))
        val[s] = (padded(f)[mapping(n, paths(s))], truth(s)[:, 0].max(1))

    def loss(m, x, t):
        z = m(x)
        return bce(aggregate(z), t[:, 0]) + 0.65 * bce(z, t[:, 1:])

    net = Classifier(n)
    opt, step = setup(net, loss, 0.012)
    tic = time.time()
    best = -1
    hist = []
    for ep in range(12):
        opt.learning_rate = schedule(ep, 12, 0.002)
        net.train()
        sample = np.column_stack(
            [rng.choice(v, (130, c)) for v, c in zip(parts, [64, 86, 30, 20, 12, 12])]
        )
        for ids in sample:
            h = x[index[ids]]
            t = u[ids]
            if rng.random() < 0.5:
                h = h[:, ::-1, ::-1]
                t[:, 1:] = t[:, 1:][:, ::-1].copy()
            step(h, t)
        z = {s: aggregate(infer(net, f)) for s, (f, y) in val.items()}
        metrics = {s: choose(z[s], y) for s, (_, y) in val.items()}
        objective = float(np.mean([part_quality(v) for v in metrics.values()]))
        hist.append(dict(epoch=ep + 1, score=objective, **metrics))
        if objective > best:
            best = objective
            net.save_weights(str(FIT / (key + ".safetensors")))
            np.savez("dev_" + key + ".npz", **z)
        print(
            key,
            ep + 1,
            " ".join(
                k + " F1={:.4f} AP={:.4f}".format(r["f1"], r["ap"])
                for k, r in metrics.items()
            ),
            "best",
            round(best, 4),
            "sec",
            round(time.time() - tic, 1),
            flush=True,
        )
    write(key + "_history.json", hist)


if __name__ == "__main__":
    for name in sys.argv[1:] or RUNS:
        fit(name)
