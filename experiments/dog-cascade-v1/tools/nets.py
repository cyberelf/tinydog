"""Training-only MLX module. Inference is exported as full integer TFLite."""

from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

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
        _h, w, ch, *_ = geometry(arch)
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
