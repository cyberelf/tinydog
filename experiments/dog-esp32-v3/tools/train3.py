"""Train a random-init streaming CNN. Inputs are actual device Mel bytes, not pretrained embeddings."""

import argparse
import json
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from context import history, measures, score, weak_targets
from contrast import normalize
from layout3 import DEEP, PAST, WIDTHS, layout
from mlx import nn
from prepare import DEV
from prepare import WORK as T


class Block(nn.Module):
    def __init__(self, a, b, k, s, pad=1):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, stride=s, padding=pad, bias=False)
        self.bn = nn.BatchNorm(b, momentum=0.04, eps=0.0001)

    def __call__(self, x):
        return nn.relu(self.bn(self.conv(x)))


class Detector(nn.Module):
    def __init__(self, widths, past):
        super().__init__()
        h, r = widths[-2:]
        kernels, strides, self.tap, self.pool = layout(widths)
        self.blocks = [
            Block(i, o, k, s)
            for i, o, k, s in zip(
                [2, *widths[:-3]], widths[:-2], kernels, strides, strict=True
            )
        ]
        self.mixer = Block(widths[self.tap] + widths[-3], h, (1, 4), 1, 0)
        self.read = nn.Linear((past + 6) * h, r, bias=False)
        self.post = nn.BatchNorm(r, momentum=0.04, eps=0.0001)
        self.head = nn.Linear(r, 7)
        self.reg = nn.Linear(h, 32)
        self.drop = nn.Dropout(0.24)
        self.hidden = h

    def encode(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.tap:
                a, b = self.pool
                short = x.reshape(len(x), 3, a, 4, b, -1).mean(axis=(2, 4))
        return self.mixer(mx.concatenate([short, x], axis=-1)).squeeze(2)

    def classify(self, h, ix):
        # Each stream element contains the last 3 bins. An entire window needs two.
        curr = h[ix[:, -1]].reshape(len(ix), 6, self.hidden)
        prev = h.mean(1)[ix[:, :-1]].mean(2)
        z = mx.concatenate([curr, prev], axis=1)
        out = self.head(
            self.drop(nn.relu(self.post(self.read(self.drop(z).flatten(1)))))
        )
        return out, self.reg(curr)


def build(parts, past):
    xs = []
    ys = []
    ids = []
    teachers = []
    total = 0
    for p in parts:
        q = np.load(T / f"{p}_labels.npz")
        a = np.load(T / f"{p}.npy", mmap_mode="r")
        i = q["ids"]
        y = q["y"] if p != "weak" else weak_targets(q["y"], i)
        start = np.r_[True, np.diff(i) != 0]
        assert not np.any((a[1:, :48] != a[:-1, 48:]).any((1, 2)) & ~start[1:])
        ends = np.arange(len(i)) + start.cumsum()
        halves = np.empty((len(i) + start.sum(), 48, 64), dtype="i1")
        halves[ends] = a[:, 48:]
        halves[ends[start] - 1] = a[start, :48]
        z = np.empty((*halves.shape, 2), "i1")
        for j in range(0, len(z), 512):
            z[j : j + 512] = normalize(halves[j : j + 512])
        xs.append(z)
        view = ends[history(i, past)] + total
        ids.append(np.stack([view - 1, view], axis=-1))
        total += len(z)
        ys.append(y)
        if p not in DEV:
            teachers.append(np.load(T / f"{p}_teach.npy"))
    return (
        mx.array(np.concatenate(xs)),
        mx.array(np.concatenate(ys)),
        np.concatenate(ids).astype("i"),
        mx.array(np.concatenate(teachers)) if teachers else None,
    )


def predict(net, pack):
    net.eval()
    x, y, ix, _ = pack
    outs = []
    for j in range(0, len(x), 512):
        h = net.encode(x[j : j + 512].astype(mx.float32) / 16)
        mx.eval(h)
        outs.append(h)
    h = mx.concatenate(outs)
    z = net.classify(h, mx.array(ix))[0]
    return measures(score(np.asarray(z)), np.asarray(y)[:, 0])


def train(
    budget,
    trainpack,
    dev,
    epochs=22,
    steps=120,
    seed=202701,
    kd=0.14,
    tag="stream",
    widths=None,
):
    widths = widths or (DEEP if tag.startswith("deep") else WIDTHS)[budget]
    name = tag + str(budget)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    x, y, ix, t = trainpack
    past = ix.shape[1] - 1
    net = Detector(widths, past)
    opt = optim.AdamW(learning_rate=0.002, weight_decay=0.035)
    mx.eval(net.parameters(), x, y, t)

    def loss(net, raw, inds, target, teach):
        b = len(raw)
        a = raw.astype(mx.float32) / 16
        # Mask a few frequency bins and randomize microphone gain/tilt.
        f = mx.arange(64)[None, None, :, None]
        u = mx.random.uniform(shape=(b, 1, 1, 4))
        mask = mx.abs(f - 74 * u[..., 0:1] + 5) > u[..., 1:2] * 3.4
        a = (
            a * (0.77 + u[..., 2:3] * 0.46)
            + (f / 64 - 0.5) * (u[..., 3:4] - 0.5) * 1.25
        ) * mask
        z, v = net.classify(net.encode(a), inds)
        valid = target[:, 1] >= 0
        bce = nn.losses.binary_cross_entropy
        main = bce(score(z), target[:, 0], reduction="none")
        sub = bce(z[:, 1:], mx.maximum(target[:, 1:7], 0.0), reduction="none").mean(1)
        return (main * mx.where(valid, 1.0, 0.57) + 0.56 * sub * valid).mean() + kd * (
            (v - teach) ** 2
        ).mean()

    value_grad = nn.value_and_grad(net, loss)
    state = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(raw, inds, target, teach):
        l, g = value_grad(net, raw, inds, target, teach)
        opt.update(net, g)
        return l

    # Batch short consecutive runs. Shared halves have the exact same augmentation.
    width = 16
    block = 16
    count = len(ix) // width
    trace = []
    best = -1
    start = time.monotonic()
    for ep in range(epochs):
        net.train()
        opt.learning_rate = 0.00155 * (1.06 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(count)[: steps * block]
        order = order[: len(order) // block * block].reshape(-1, block)
        tot = 0
        for n, rows in enumerate(order):
            sample = (rows[:, None] * width + np.arange(width)).ravel()
            a = ix[sample]
            need, inv = np.unique(a, return_inverse=True)
            padded = ((len(need) + 63) // 64) * 64
            take = mx.array(np.pad(need, (0, padded - len(need)), mode="wrap"))
            loc = mx.array(inv.reshape(a.shape).astype("i"))
            i = mx.array(sample.astype("i"))
            l = step(x[take], loc, y[i], t[i])
            mx.eval(l, state)
            tot += l.item()
            if ep == 0 and n in (0, 15, 63):
                print(
                    name,
                    "batch",
                    n + 1,
                    round(time.monotonic() - start, 2),
                    l.item(),
                    flush=True,
                )
        metrics = {p: predict(net, d) for p, d in dev.items()}
        v, c = [metrics[p]["score"] for p in DEV]
        q = 0.65 * (v + c) / 2 + 0.35 * min(v, c)
        rec = dict(epoch=ep + 1, score=q, loss=tot / len(order), **metrics)
        trace.append(rec)
        print(
            name,
            ep + 1,
            round(time.monotonic() - start, 1),
            round(rec["loss"], 4),
            *(
                f"{p} {100 * m['precision']:.2f}/{100 * m['recall']:.2f}/{100 * m['f1']:.2f}"
                for p, m in metrics.items()
            ),
            "*" if q > best else "",
            flush=True,
        )
        if q > best:
            best = q
            net.save_weights(str(T / (name + ".npz")))
        cfg = {
            "budget": budget,
            "widths": widths,
            "hidden": widths[-2],
            "past": past,
            "future": 0,
            "kd": kd,
            "steps": steps,
            "seed": seed,
            "epochs": epochs,
            "trace": trace,
        }
        (T / (name + ".json")).write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("budgets", nargs="+", type=int, choices=WIDTHS)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--seed", type=int, default=202701)
    args = ap.parse_args()
    data = build(["strong", "room", "strong4000", "room4000", "weak"], PAST)
    dev = {p: build([p], PAST) for p in DEV}
    for b in args.budgets:
        train(b, data, dev, args.epochs, args.steps, args.seed, tag=args.tag)
