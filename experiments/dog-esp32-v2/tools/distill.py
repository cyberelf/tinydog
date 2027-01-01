"""Train a causal projection and classifier. Only training partitions need teacher outputs."""

import json
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from context import history, measures, score, weak_data
from mlx import nn
from prepare import DEV, TRAIN
from prepare import WORK as T


class Local(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.squeeze = nn.Linear(channels, out, bias=False)
        self.bn = nn.BatchNorm(out, eps=1e-4, momentum=0.04)
        self.geom = nn.Conv2d(out, out, 3, padding=1, groups=out, bias=False)
        self.post = nn.BatchNorm(out, eps=1e-4, momentum=0.04)

    def __call__(self, x):
        a = nn.relu(self.bn(self.squeeze(x)))
        return nn.relu(self.post(self.geom(a)))


class Student(nn.Module):
    def __init__(self, channels, hidden, past, aux, mode="linear", drop=0.3):
        super().__init__()
        self.past = past
        self.mode = mode
        if mode == "local":
            self.local = Local(channels, 96)
            channels = 96
        if mode == "band":
            self.local = Local(channels, 64)
            channels = 256
        self.project = nn.Linear(channels, hidden, bias=False)
        self.scale = nn.BatchNorm(hidden, eps=1e-4, momentum=0.04)
        self.read = nn.Linear((6 + past) * hidden, 96, bias=False)
        self.post = nn.BatchNorm(96, eps=1e-4, momentum=0.04)
        self.head = nn.Linear(96, 7)
        self.reg = nn.Linear(hidden, aux)
        self.drop = nn.Dropout(drop)

    def encode(self, x):
        if self.mode in ("band", "local"):
            x = self.local(x)
            if self.mode == "band":
                x = x.flatten(2)
        a = nn.relu(self.scale(self.project(x)))
        return a.mean(-2) if self.mode in ("local", "map") else a

    def __call__(self, features, idx):
        h = self.encode(features)
        current = h[idx[:, -1]]
        prev = h.mean(1)[idx[:, :-1]]
        features = self.drop(mx.concatenate([current, prev], axis=1))
        logits = self.head(
            self.drop(nn.relu(self.post(self.read(features.flatten(1)))))
        )
        return logits, self.reg(current)


def load(p, k, mode="linear"):
    if k > 100:
        assert mode == "linear"
        a, y, ids = load(p, k // 100, mode)
        b, _, _ = load(p, k % 100, mode)
        return np.concatenate([a, b], axis=2), y, ids
    prefix = "map" if mode in ("local", "map", "band") else "mean"
    path = T / f"{p}_{prefix}{k}.npy"
    labels = np.load(T / f"{p}_labels.npz")
    y = labels["y"] if p != "weak" else weak_data(k)[1]
    return np.load(path), y, labels["ids"]


def build(parts, k, mode, past, weighted):
    xs, ys, inds, tgt = [], [], [], []
    for p in parts:
        x, y, ids = load(p, k, mode)
        xs.append(x)
        inds.append(history(ids, past) + sum(len(t) for t in ys))
        if weighted:
            y = np.column_stack([y, np.full(len(y), float(p.startswith("room")), "f")])
        ys.append(y)
        tgt.append(np.load(T / f"{p}_teach.npy"))
    return [mx.array(np.concatenate(z)) for z in (xs, ys, inds, tgt)]


def predict(net, x, m):
    net.eval()
    h = mx.concatenate(
        [
            net.encode(mx.array(x[i : i + 256]).astype(mx.float32))
            for i in range(0, len(x), 256)
        ]
    )
    mx.eval(h)
    means = h.mean(1)
    out = []
    for z in np.array_split(m, max(1, len(m) // 512)):
        j = mx.array(z)
        a = mx.concatenate([h[j[:, -1]], means[j[:, :-1]]], axis=1)
        out.append(np.asarray(net.head(nn.relu(net.post(net.read(a.flatten(1)))))))
    return np.vstack(out)


def train(
    name,
    k=9,
    past=8,
    hidden=64,
    mode="linear",
    expert="joint",
    kd=0.14,
    epochs=12,
    seed=2307,
    channels=0.20,
    drop=0.3,
    shift=False,
    room_weight=1.0,
):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    start = time.time()
    main = {"joint": TRAIN, "home": ("room",), "voice": ("strong",)}[expert]
    parts = (
        list(main)
        + ([p + "4000" for p in main] if shift else [])
        + (["weak"] if expert != "voice" else [])
    )
    x, y, index, t = build(parts, k, mode, past, room_weight != 1.0)
    val = {}
    for p in DEV:
        v, u, ids = load(p, k, mode)
        val[p] = v, u[:, 0], history(ids, past)
    net = Student(x.shape[-1], hidden, past, t.shape[-1], mode, drop)
    opt = optim.AdamW(learning_rate=0.001, weight_decay=0.035)
    mx.eval(net.parameters(), x, y, index, t)

    def loss(net, x, idx, y, t):
        mask = mx.random.bernoulli(
            1.0 - channels, (x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],)
        )
        z, pred = net((x * mask).astype(mx.float32) / (1.0 - channels), idx)
        valid = y[:, 1] >= 0
        bce = nn.losses.binary_cross_entropy
        ce = bce(score(z), y[:, 0], reduction="none")
        aux = bce(z[:, 1:], mx.maximum(y[:, 1:7], 0.0), reduction="none").mean(1)
        values = mx.where(valid, 1.0, 0.57) * ce + 0.56 * aux * valid
        if room_weight != 1.0:
            values = (1 + (room_weight - 1) * y[:, 7]) * values
        return values.mean() + kd * ((pred - t) ** 2).mean()

    vg = nn.value_and_grad(net, loss)
    state = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(b, ix, r, u):
        value, grad = vg(net, b, ix, r, u)
        opt.update(net, grad)
        return value

    # Sample short contiguous runs, gathering history once per run.
    width = 8
    size = 24
    rows = np.arange(len(x) // width * width).reshape(-1, width)
    offsets = np.asarray(index).copy()
    size_row = width + past
    start_offset = rows[:, 0] - past
    gather = np.maximum(start_offset[:, None] + np.arange(size_row), 0).astype("i")
    remap = offsets[rows] - start_offset[:, None, None]
    assert np.array_equal(
        gather[np.arange(len(rows))[:, None, None], remap], offsets[rows]
    )
    trace = []
    best = -1
    for ep in range(epochs):
        net.train()
        opt.learning_rate = 0.00135 * (1.06 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(len(rows))
        total = 0.0
        for n, chunk in enumerate(order[: len(order) // size * size].reshape(-1, size)):
            # Share a fixed block of history across consecutive examples.
            base = rows[chunk].ravel().astype("i")
            bx = mx.array(base)
            need = gather[chunk].ravel()
            back = remap[chunk] + np.arange(size)[:, None, None] * size_row
            value = step(
                x[mx.array(need.astype("i"))],
                mx.array(back.astype("i").reshape(len(base), -1)),
                y[bx],
                t[bx],
            )
            mx.eval(value, state)
            total += value.item()
        pred = {p: predict(net, v, m) for p, (v, u, m) in val.items()}
        res = {p: measures(score(pred[p]), val[p][1]) for p in DEV}
        a, b = [res[p]["score"] for p in DEV]
        quality = {
            "joint": 0.65 * (a + b) / 2 + 0.35 * min(a, b),
            "voice": a,
            "home": b,
        }[expert]
        trace.append(dict(epoch=ep + 1, loss=total / (n + 1), score=quality, **res))
        print(
            name,
            ep + 1,
            "%.1f" % (time.time() - start),
            "%.4f" % (total / (n + 1)),
            *(
                (
                    "{} {:.2f}/{:.2f}/{:.2f}".format(
                        p, 100 * r["precision"], 100 * r["recall"], 100 * r["f1"]
                    )
                )
                for p, r in res.items()
            ),
            "*" if quality > best else "",
            flush=True,
        )
        if quality > best:
            best = quality
            net.save_weights(str(T / (name + ".npz")))
            np.savez(T / (name + "_scores.npz"), **pred)
        (T / (name + ".json")).write_text(
            json.dumps(
                {
                    "tap": k,
                    "past": past,
                    "future": 0,
                    "hidden": hidden,
                    "mode": mode,
                    "expert": expert,
                    "kd": kd,
                    "room_weight": room_weight,
                    "shift": shift,
                    "drop": drop,
                    "channels": channels,
                    "seed": seed,
                    "trace": trace,
                },
                indent=2,
            )
        )
