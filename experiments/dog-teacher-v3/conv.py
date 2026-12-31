"""Residual CNN trained on strong event labels and a window-level detection loss."""

import math
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as opt
import numpy as np
from mlx import nn

from data import ROOT, load, write
from metrics import choose, desc, objective


class Layer(nn.Module):
    def __init__(self, c, d, k=3, stride=1, act=True):
        super().__init__()
        self.c = nn.Conv2d(c, d, k, stride=stride, padding=k // 2, bias=False)
        self.b = nn.BatchNorm(d, momentum=0.08, eps=1.0e-4)
        self.act = act

    def __call__(self, x):
        x = self.b(self.c(x))
        return nn.silu(x) if self.act else x


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.first = Layer(c, c)
        self.last = Layer(c, c, act=False)

    def __call__(self, x):
        return nn.silu(x + self.last(self.first(x)))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [
            Layer(1, 24, 5, 2),
            Layer(24, 40, 3, 2),
            Residual(40),
            Layer(40, 64, 3, 2),
            Residual(64),
            Layer(64, 96, 3, (1, 2)),
            Residual(96),
            Layer(96, 144, 3, (1, 2)),
            Residual(144),
        ]
        self.dropout = nn.Dropout(0.25)
        self.head = nn.Linear(144, 1)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(self.dropout(x.mean(2)))[:, :, 0]


def aggregate(z):
    return z.max(-1) * 0.85 + z.mean(-1) * 0.15


def setup(m, loss, wd=0.025):
    mx.eval(m.parameters())
    optimizer = opt.AdamW(learning_rate=0.001, weight_decay=wd)
    state = [m.state, optimizer.state, mx.random.state]
    vg = nn.value_and_grad(m, loss)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        v, g = vg(m, x, y)
        g, _ = opt.clip_grad_norm(g, 3.0)
        optimizer.update(m, g)
        return v

    def run(x, y):
        v = step(mx.array(x), mx.array(y))
        mx.eval(state, v)

    return optimizer, run


def schedule(i, n, lr):
    return lr * (
        0.02 + 0.98 * min(1.0, 0.3 + 0.4 * i) * 0.5 * (1 + math.cos(math.pi * i / n))
    )


def normalize(x):
    p = x.max((1, 2), keepdims=True)
    return np.clip((x - 0.50 * p + 15) / 21.0, -2.2, 2.8).astype("f")


def infer(m, x, bs=96):
    m.eval()
    return np.concatenate(
        [np.asarray(m(mx.array(x[j : j + bs]))) for j in range(0, len(x), bs)]
    )


def predict(m, db):
    return infer(m, normalize(db)[..., None])


def targets(t, bins):
    parts = np.array_split(t, bins, axis=1)
    return np.column_stack(
        [t.max(1)] + [0.5 * b.max(1) + 0.5 * b.mean(1) for b in parts]
    )


def bce(a, b):
    return nn.losses.binary_cross_entropy(a, b, with_logits=True, reduction="mean")


def run_train(seed, epochs=18):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    m = Teacher()
    train = normalize(load("train", "mel"))
    v = normalize(load("valid", "mel"))[..., None]
    t = targets(load("train", "time"), 13)
    noise = np.where(t[:, 0] == 0)[0]
    y = load("valid", "time").max(1)

    def loss(m, x, t):
        z = m(x)
        return bce(aggregate(z), t[:, 0]) + 0.95 * bce(z, t[:, 1:])

    optimizer, run = setup(m, loss)
    tic = time.time()
    history = []
    best = -1
    name = "conv" + str(seed)
    for ep in range(epochs):
        m.train()
        optimizer.learning_rate = schedule(ep, epochs, 0.002)
        order = rng.permutation(len(train))
        for i in range(0, len(order) - 63, 64):
            idx = order[i : i + 64]
            x = train[idx]
            u = t[idx]
            if rng.random() < 0.5:
                x = x[:, ::-1, :]
                u[:, 1:] = u[:, 1:][:, ::-1].copy()
            if rng.random() < 0.55:
                bg = train[rng.choice(noise, len(x))] - rng.uniform(
                    0.4, 1.8, (len(x), 1, 1)
                ).astype("f")
                x = np.maximum(x, bg)
            x = x + rng.normal(0, 0.13, (len(x), 1, 1)).astype("f")
            x += rng.normal(0, 0.20, (len(x), 1, 1)).astype("f") * np.linspace(
                -1, 1, 80, dtype="f"
            )
            if rng.random() < 0.45:
                f = int(rng.integers(1, 4)) * rng.choice([-1, 1])
                x = np.roll(x, f, axis=2)
                if f > 0:
                    x[:, :, :f] = x[:, :, f : f + 1]
                else:
                    x[:, :, f:] = x[:, :, f - 1 : f]
            if rng.random() < 0.7:
                j = int(rng.integers(72))
                x[:, :, j : j + int(rng.integers(3, 10))] = -0.7
            if rng.random() < 0.5:
                j = int(rng.integers(93))
                x[:, j : j + int(rng.integers(2, 10)), :] = -0.7
            run(x[..., None], u)
        a = infer(m, v)
        z = aggregate(a)
        metrics = choose(z, y)
        score = objective(metrics)
        history.append(dict(epoch=ep + 1, score=score, **metrics))
        if score > best:
            m.save_weights(str(ROOT / "models" / (name + ".safetensors")))
            np.save(name + "_valid.npy", a)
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
    run_train(int(sys.argv[1]))
