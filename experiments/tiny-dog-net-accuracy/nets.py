"""Training-only MLX module. Inference is exported as full integer TFLite."""

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

# channels, kernel, stride, padding. A temporal average preserves frequency position.
ARCH = {
    "tone": [(12, 5, 2, 0), (20, 3, 1, 1), (24, 3, 2, 0), (28, 3, 2, 0), (36, 3, 1, 1)],
    "slim": [(10, 3, 2, 0), (18, 3, 2, 0), (28, 3, 2, 0), (28, 3, 1, 1)],
    "mid": [(12, 3, 2, 0), (24, 3, 2, 0), (32, 3, 2, 0), (36, 3, 1, 1)],
    "large": [
        (16, 3, 2, 0),
        (24, 3, 2, 0),
        (36, 3, 1, 1),
        (40, 3, 2, 0),
        (48, 3, 1, 1),
    ],
    "fast": [(8, 5, 2, 0), (16, 3, 2, 0), (24, 3, 2, 0), (32, 3, 1, 1)],
    "deep": [
        (12, 3, 2, 0),
        (20, 3, 1, 1),
        (24, 3, 2, 0),
        (32, 3, 1, 1),
        (40, 3, 2, 0),
        (48, 3, 1, 1),
    ],
    "micro": [(8, 3, 2, 0), (12, 3, 2, 0), (20, 3, 2, 0), (24, 3, 1, 1)],
    "light": [(8, 3, 2, 0), (16, 3, 2, 0), (24, 3, 2, 0)],
}


def geometry(arch, inp=(49, 64), channels=1):
    h, w = inp
    c = channels
    weights = 0
    macs = 0
    for out, k, s, p in ARCH[arch]:
        h = (h + 2 * p - k) // s + 1
        w = (w + 2 * p - k) // s + 1
        weights += (k * k * c + 1) * out
        macs += k * k * c * out * h * w
        c = out
    return h, w, c, weights, macs


class CNN(nn.Module):
    def __init__(self, arch, out, kind="breed", channels=1):
        super().__init__()
        self.kind = kind
        h, w, ch, *_ = geometry(arch)
        self.layers = []
        self.norms = []
        c = channels
        for co, k, s, p in ARCH[arch]:
            self.layers.append(nn.Conv2d(c, co, k, stride=s, padding=p, bias=False))
            self.norms.append(nn.BatchNorm(co, eps=1e-4, momentum=0.08))
            c = co
        self.drop = nn.Dropout(0.18)
        self.head = nn.Linear(w * ch, out)

    def __call__(self, x):
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = nn.relu(norm(layer(x)))
        if self.kind == "frame":
            return self.head(self.drop(x.reshape(x.shape[0], x.shape[1], -1)))[:, :, 0]
        return self.head(self.drop(x.mean(1).reshape(x.shape[0], -1)))


def expand(x):
    return x[..., None] if x.ndim == 3 else x


def infer(m, x):
    m.eval()
    return np.concatenate(
        [np.array(m(mx.array(expand(x[j : j + 128])))) for j in range(0, len(x), 128)]
    )


def rates(logits, y):
    pred = np.argsort(-logits, axis=1, kind="stable")
    return np.array(
        [(pred[:, 0] == y).mean(), (pred[:, :2] == y[:, None]).any(1).mean()]
    )


def binary(z, y):
    order = np.argsort(-z)
    p = z[order]
    tp = np.cumsum(y[order])
    n = np.arange(len(y)) + 1
    precision = tp / n
    recall = tp / tp[-1]
    f = 2 * tp / (n + tp[-1])
    f[:-1][p[1:] == p[:-1]] = 0
    k = np.argmax(f)
    return float(p[k]), np.array([f[k], precision[k], recall[k]])


def setup(m, loss, wd=0.02):
    mx.eval(m.parameters())
    opt = optim.AdamW(learning_rate=0.003, weight_decay=wd)
    state = [m.state, opt.state, mx.random.state]
    vg = nn.value_and_grad(m, loss)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        val, g = vg(m, x, y)
        opt.update(m, g)
        return val

    def run(x, y):
        v = step(mx.array(expand(x)), mx.array(y))
        mx.eval(state, v)

    return opt, run


def augment(x, rng, level):
    if x.ndim == 4:
        shift = int(rng.integers(-7, 8))
        v = np.roll(x, shift, axis=1)
        v[..., 0] += (
            rng.normal(0, 0.07, (len(x), 1, 1)).astype("f")
            * np.linspace(-1, 1, 64, dtype="f")[None, None, :]
        )
        v[..., 0] *= rng.uniform(0.86, 1.14, (len(x), 1, 1)).astype("f")
        if level >= 2:
            shift = int(rng.integers(-1, 2))
            v[..., 0] = np.roll(v[..., 0], shift, axis=2)
            if shift == 1:
                v[:, :, 0, 0] = v[:, :, 1, 0]
            elif shift == -1:
                v[:, :, -1, 0] = v[:, :, -2, 0]
        if rng.random() < 0.65:
            t = int(rng.integers(59))
            v[:, :, t : t + int(rng.integers(1, 6)), :] = 0.0
        if rng.random() < 0.5:
            t = int(rng.integers(43))
            v[:, t : t + int(rng.integers(1, 7)), :, :] = 0.0
        return np.clip(v, -1, 1)
    n, h, w = x.shape
    if level:
        x = np.roll(x, int(rng.integers(-7, 8)), axis=1)
        # Smooth spectral tilt, contrast, and room/recording variation.
        x += (
            rng.normal(0, 0.075, (n, 1, 1)).astype("f")
            * np.linspace(-1, 1, w, dtype="f")[None, None, :]
        )
        x *= rng.uniform(0.85, 1.15, (n, 1, 1)).astype("f")
        floor = rng.uniform(-1.4, -0.62, (n, 1, 1)).astype("f")
        np.maximum(x, floor, out=x)
        if rng.random() < 0.65:
            t = int(rng.integers(w - 5))
            x[:, :, t : t + int(rng.integers(1, 6))] = -0.15
        if rng.random() < 0.5:
            t = int(rng.integers(h - 6))
            x[:, t : t + int(rng.integers(1, 7)), :] = -0.15
    if level >= 2:
        if rng.random() < 0.7:
            d = rng.choice([-1, 1])
            x = np.roll(x, d, axis=2)
            if d == 1:
                x[:, :, 0] = x[:, :, 1]
            else:
                x[:, :, -1] = x[:, :, -2]
        if rng.random() < 0.5:
            z = rng.uniform(-0.15, 0.15, (n, 1, 5)).astype("f")
            f = np.linspace(0, 3.999, w)
            k = f.astype(int)
            x += z[:, :, k] + (z[:, :, k + 1] - z[:, :, k]) * (f - k).astype("f")
    return np.clip(x, -1.0, 1.0)


def schedule(ep, total):
    return 0.00015 + 0.0032 * (1 + math.cos(math.pi * ep / total)) * 0.5
