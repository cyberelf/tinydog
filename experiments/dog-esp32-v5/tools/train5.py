"""Train on INT8 device embeddings, weighting domains and classes independently."""

import argparse
import json
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from context import history, score, weak_targets
from encode5 import T
from mlx import nn
from score_ba import best_cut

DEV = ("valid", "cal")
CFG = {
    "control": {},
    "equal": {"balanced": 1.0},
    "domain": {"balanced": 1.0, "domain": 0.5},
    "edge": {"balanced": 1.0, "domain": 0.5, "edge": 1.0},
    "adaptive": {
        "balanced": 0.65,
        "domain": 1.0,
        "edge": 0.35,
        "past": 10,
        "width": 128,
    },
    "long": {"balanced": 1.0, "domain": 0.35, "past": 16, "width": 128},
    "near": {"balanced": 1.0, "domain": 0.5, "past": 3, "width": 128},
    "more": {
        "balanced": 1.0,
        "domain": 0.5,
        "edge": 0.3,
        "past": 8,
        "width": 160,
        "shift": True,
    },
    "room": {
        "balanced": 1.0,
        "domain": 0.25,
        "edge": 0.35,
        "past": 10,
        "width": 128,
        "room": 2,
    },
    "short": {"balanced": 1.0, "edge": 0.4, "domain": 0.45, "past": 3, "width": 40},
    "shortmix": {
        "balanced": 1.0,
        "edge": 0.4,
        "domain": 0.45,
        "past": 3,
        "width": 40,
        "shift": True,
    },
    "mini": {"balanced": 1.0, "domain": 0.25, "past": 2, "width": 32},
    "small": {"balanced": 1.0, "domain": 0.45, "width": 40},
    "base": {"width": 40},
    "smallmix": {"balanced": 0.65, "domain": 0.4, "shift": True, "width": 40},
    "tiny": {
        "balanced": 1,
        "domain": 0.5,
        "edge": 0.6,
        "width": 32,
        "past": 2,
        "shift": True,
    },
    "inside": {"balanced": 1, "room": 0, "past": 3, "width": 128, "seed": 9144},
    "inside2": {
        "balanced": 0.55,
        "room": 0,
        "past": 8,
        "width": 96,
        "edge": 0.45,
        "seed": 8547,
    },
    "innermix": {
        "balanced": 1,
        "room": 0,
        "past": 3,
        "width": 96,
        "edge": 0.5,
        "shift": True,
    },
    "innerdry": {
        "balanced": 1,
        "room": 0,
        "past": 6,
        "width": 96,
        "weak": False,
        "seed": 3217,
    },
    "near2": {"balanced": 1, "domain": 0.5, "past": 3, "width": 128, "seed": 7613},
    "near3": {"balanced": 1, "domain": 0.5, "past": 3, "width": 128, "seed": 6219},
    "nearmix": {
        "balanced": 1,
        "edge": 0.45,
        "domain": 0.5,
        "past": 3,
        "width": 128,
        "seed": 7428,
        "shift": True,
    },
    "shorter": {"balanced": 1.0, "domain": 0.5, "past": 2, "width": 80, "seed": 2458},
    "bark": {"balanced": 1, "room": -1, "past": 3, "width": 96, "seed": 5547},
    "bark2": {
        "balanced": 0.5,
        "room": -1,
        "past": 8,
        "width": 96,
        "edge": 0.3,
        "seed": 1573,
    },
    "barkmix": {"balanced": 1, "room": -1, "past": 4, "width": 96, "shift": True},
    "barkwide": {
        "balanced": 1,
        "room": -1,
        "past": 8,
        "width": 128,
        "shift": True,
        "seed": 5547,
    },
    "dry": {"balanced": 1.0, "domain": 0.5, "weak": False},
}


def data(p, source):
    d = np.load(T / f"{p}_labels.npz")
    x = np.load(T / f"{source}_{p}.npy", mmap_mode="r")
    ids, y = d["ids"], d["y"]
    if p == "weak":
        y = weak_targets(y, ids)
    return x, ids, y


class Context(nn.Module):
    def __init__(self, channels, past, width):
        super().__init__()
        self.projected = channels > 64
        if self.projected:
            self.project = nn.Linear(channels, 64, bias=False)
            self.scale = nn.BatchNorm(64, momentum=0.045, eps=0.0001)
        self.read = nn.Linear(min(channels, 64) * (6 + past), width, bias=False)
        self.post = nn.BatchNorm(width, momentum=0.045, eps=0.0001)
        self.head = nn.Linear(width, 8)
        self.drop = nn.Dropout(0.32)

    def __call__(self, x):
        if self.projected:
            x = nn.relu(self.scale(self.project(x)))
        z = mx.concatenate([x[:, -1], x[:, :-1].mean(2)], axis=1).reshape(len(x), -1)
        return self.head(self.drop(nn.relu(self.post(self.read(self.drop(z))))))


def train(
    source,
    name,
    balanced=0,
    edge=0,
    domain=0,
    weak=True,
    shift=False,
    past=6,
    width=96,
    epochs=11,
    seed=5140,
    room=1,
):
    run = source + "_" + name
    cfg = {**locals()}
    start = time.time()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    xx = []
    yy = []
    indices = []
    offset = 0
    parts = (
        ["strong", "room"]
        + (["strong4000", "room4000"] if shift else [])
        + (["weak"] if weak else [])
    )
    if room < 0:
        parts = [s for s in parts if s.startswith("strong")]
    if room == 0:
        parts = [s for s in parts if not s.startswith("strong")]
    for p in parts:
        x, ids, y = data(p, source)
        xx.append(x)
        indices.append(history(ids, past) + offset)
        offset += len(x)
        rate = y[:, 0].mean()
        wt = (1 - balanced) + balanced * 0.5 * (
            y[:, 0] / rate + (1 - y[:, 0]) / (1 - rate)
        )
        if p == "weak":
            wt *= 0.42
        else:
            cnt = y[:, 1:7].sum(1)
            wt *= 1 + edge * ((cnt > 0) & (cnt <= 2))
            wt *= 14000 / len(y)
        if p.startswith("room") and room:
            wt *= room
        yy.append(
            np.column_stack(
                [y, wt, np.full(len(y), float(not p.startswith("strong")))]
            ).astype("f")
        )
    x = mx.array(np.concatenate(xx))
    idx = mx.array(np.concatenate(indices))
    y = mx.array(np.concatenate(yy))
    net = Context(x.shape[-1], past, width)
    opt = optim.AdamW(learning_rate=0.002, weight_decay=0.04)
    mx.eval(net.parameters(), x, idx, y)
    dev = []
    for p in DEV if room > 0 else (("cal",) if room == 0 else ("valid",)):
        xd, ids, yd = data(p, source)
        dev.append((mx.array(xd), mx.array(history(ids, past)), yd[:, 0].astype(bool)))

    def norm(b):
        return (b.astype(mx.float32) + 128) / 24

    def loss(model, raw, t):
        b = norm(raw)
        prob = 0.82 if model.projected else 0.90
        mask = mx.random.bernoulli(prob, (b.shape[0], 1, 1, b.shape[-1])).astype(
            b.dtype
        )
        out = model(b * mask / prob)
        bce = nn.losses.binary_cross_entropy
        ce = bce(score(out[:, :7]), t[:, 0], reduction="none")
        aux = bce(out[:, 1:7], mx.maximum(t[:, 1:7], 0), reduction="none").mean(1)
        return ((ce + 0.5 * aux * (t[:, 1] >= 0)) * t[:, 7]).mean() + domain * bce(
            out[:, 7], t[:, 8]
        )

    vg = nn.value_and_grad(net, loss)
    states = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=states, outputs=states)
    def step(b, t):
        lo, g = vg(net, b, t)
        opt.update(net, g)
        return lo

    best = -1
    trace = []
    for ep in range(epochs):
        net.train()
        opt.learning_rate = 0.0015 * (1.1 + np.cos(np.pi * ep / epochs))
        bs = 256
        for j in rng.permutation(len(y))[: len(y) // bs * bs].reshape(-1, bs):
            k = mx.array(j.astype("i"))
            lo = step(x[idx[k]], y[k])
            mx.eval(lo, states)
        net.eval()
        pairs = []
        for xd, m, target in dev:
            z = np.concatenate(
                [
                    np.asarray(score(net(norm(xd[m[j : j + 256]]))[:, :7]))
                    for j in range(0, len(m), 256)
                ]
            )
            pairs.append((z, target))
        cut, metric = best_cut(pairs)
        ba = [
            float(((z[t] >= cut).mean() + (z[~t] < cut).mean()) / 2) for z, t in pairs
        ]
        trace.append({"epoch": ep + 1, "cut": cut, "ba": ba, "mean": metric})
        if metric > best:
            best = metric
            net.save_weights(str(T / (run + ".npz")))
        if ep == 0:
            print(run, ep, ba, round(time.time() - start, 1), flush=True)
    row = max(trace, key=lambda r: r["mean"])
    (T / (run + ".json")).write_text(
        json.dumps({**cfg, "trace": trace, "best": row}, indent=2)
    )
    print(
        "best",
        run,
        row["epoch"],
        *[round(100 * r, 2) for r in [row["mean"], *row["ba"]]],
        round(time.time() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    for name in args.names:
        train(args.source, name, **CFG[name])
