"""Trainable temporal classifier above frozen BEATs features."""

import mlx.core as mx
import numpy as np
from mlx import nn

from data import rows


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
