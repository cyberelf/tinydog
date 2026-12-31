"""Timing models with matched training schedules and optional speech representations."""

from dataclasses import dataclass

import numpy as np
import torch
from cache11 import CACHE
from cells25 import features, layout, target
from clean14 import usable
from encode29 import matrix
from fit12 import boundaries
from model25 import Block
from speech29 import DIM
from torch import nn
from torch.nn import functional as F

MODES = ["base", "speech", "fusion", "condition", "speechweight"]
ACOUSTIC = 775


class Unit(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    def __init__(self, mode, h=72):
        super().__init__()
        self.mode = mode
        self.sound = Unit(ACOUSTIC, h) if mode != "speech" else None
        self.language = (
            nn.ModuleList([Unit(768, 32) for _ in range(4)]) if mode != "base" else None
        )
        if self.language is not None:
            self.projection = Unit(128, h)
        self.conditional = mode == "condition"
        if self.conditional:
            self.mix = nn.Linear(h * 2 + 1, h)
        self.drop = nn.Dropout1d(0.20)
        self.blocks = nn.ModuleList([Block(h, k, 0.23) for k in [1, 2, 4, 1, 8]])
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 3))

    def forward(self, inputs, mask):
        raw = inputs[:, :, :-1]
        if self.training:
            raw = self.drop(raw.transpose(1, 2)).transpose(1, 2)
        if self.sound is not None:
            sound = self.sound(raw[:, :, :ACOUSTIC])
        if self.language is not None:
            items = [
                f(x)
                for f, x in zip(
                    self.language, raw[:, :, ACOUSTIC:].split(768, 2), strict=True
                )
            ]
            u = torch.stack(items, 2)
            if self.training:
                u = u * F.dropout(torch.ones_like(u[:, :1, :, :1]), 0.15, True)
            z = self.projection(u.flatten(2))
        if self.sound is None:
            out = z
        elif self.language is None:
            out = sound
        elif self.conditional:
            gate = self.mix(torch.cat([sound, z, inputs[:, :, -1:]], 2)).sigmoid()
            out = sound + gate * z
        else:
            out = sound + 0.50 * z
        m = mask[:, :, None]
        out = out * m
        for layer in self.blocks:
            out = layer(out, m)
        q = self.head(out)
        return q, None, q


@dataclass
class Batch:
    a: torch.Tensor
    n: np.ndarray
    samples: np.ndarray
    weights: np.ndarray
    mu: np.ndarray
    sd: np.ndarray


def speech_level(p):
    # Same observable at training and inference. One weight per window start.
    g, st = boundaries(p)
    _, _, lengths, start = layout(p)
    level = np.load(CACHE / p / "yam.npy", mmap_mode="r")[:, 0]
    j = (np.arange(int(lengths.sum())) - np.repeat(start, lengths)) // 5
    at = np.minimum(j, np.repeat(np.bincount(g) - 1, lengths)) + np.repeat(st, lengths)
    if not np.array_equal(level[at[start[g] + (np.arange(len(g)) - st[g]) * 5]], level):
        raise ValueError("speech alignment")
    return level[at]


def rowset(p, train):
    x = features(p)
    y = matrix(p)
    _, n, l, st = layout(p)
    if y.shape != (len(x), DIM) or x.shape[1] != ACOUSTIC:
        raise ValueError("row alignment")
    w = np.ones(len(n), "f")
    if train:
        t = target(p)
        ok = usable(p)
        if p == "animal":
            w *= 0.63
        elif p == "extra":
            w *= np.where(np.maximum.reduceat(t[:, 0], st), 0.8, 0.24)
    else:
        t = np.zeros((len(x), 6), "f")
        ok = np.ones(len(n), bool)
    ids = np.flatnonzero(np.repeat(ok, l))
    return x, y, ids, np.column_stack([speech_level(p), t]), l[ok], n[ok], w[ok]


def blocks(sources):
    for x, y, ids, t, _, _, _ in sources:
        for k in range(0, len(ids), 2048):
            ix = ids[k : k + 2048]
            yield np.column_stack([x[ix], y[ix]]).astype("f"), t[ix]


def prepare(parts, stats=None):
    src = [rowset(p, stats is None) for p in parts]
    l, n, w = [np.concatenate([s[a] for s in src]) for a in (4, 5, 6)]
    if stats is None:
        a, b = np.zeros((2, ACOUSTIC + DIM), "d")
        count = 0
        for x, _ in blocks(src):
            a += x.sum(0, dtype="d")
            b += (x * x).sum(0, dtype="d")
            count += len(x)
        mu = (a / count).astype("f")
        sd = np.sqrt(np.maximum(0.005**2, b / count - (a / count) ** 2)).astype("f")
    else:
        mu, sd = stats
    store = np.empty((int(l.sum()), len(mu) + 7), "f2")
    pos = 0
    for x, y in blocks(src):
        data = store[pos : pos + len(y)]
        x -= mu
        x /= sd
        np.clip(x, -6.0, 6.0, out=x)
        if not np.isfinite(x).all():
            raise ValueError("bad input")
        data[:, :-7] = x
        data[:, -7:] = y
        pos += len(x)
    if pos != len(store):
        raise ValueError("unfilled data")
    return Batch(torch.from_numpy(store), l, n, w, mu, sd)


def gather(d, start, span, ids, device):
    t = np.arange(span)[None, :]
    valid = t < d.n[ids, None]
    loc = start[ids, None] + np.minimum(t, d.n[ids, None] - 1)
    obs = torch.index_select(d.a, 0, torch.from_numpy(loc.reshape(-1))).reshape(
        *loc.shape, -1
    )
    x = obs.to(device=device, dtype=torch.float32)
    return x[:, :, :-6], x[:, :, -6:], torch.from_numpy(valid).to(device)


def loss(z, y, m, w, voice, specialize):
    value = y[:, :, :3]
    keep = y[:, :, 3:] * m[:, :, None]
    level = keep * z.new_tensor([0.45, 0.55, 1.0])
    if specialize:
        level = level * (1.0 + 2.0 * voice[:, :, None])
    cost = level * (F.softplus(z) - value * z)
    return (cost * w[:, None, None]).sum() / (level * w[:, None, None]).sum().clamp_min(
        1.0
    )
