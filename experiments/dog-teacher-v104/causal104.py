"""A causal onset and activity head. All normalization constants come from training."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from clean14 import usable
from event102 import EPS, groups, clipped
from learn13 import refs
from rolling103 import TRAIN, DEV, SR, ends, load

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
TMP = Path("local104")


def raw(p):
    n, c, prob, emb = load(p)
    t = np.log(0.00001 + prob) - np.log(1.00001 - prob)
    x = np.column_stack(
        [t[:, 67:81], t[:, [0, 36, 38, 40, 41, 132]], emb.astype("f"), t]
    ).astype("f")
    return n, c, x


def label(n, iv):
    r = clipped(dict(samples=n, reference=iv))
    t = ends(n) / SR
    start = np.array([e[0][0] for e in groups(r)])

    def hit(width):
        return np.any(
            np.array(
                [(t > a + EPS) & (t - width < b - EPS) for a, b in r]
                + [np.zeros(len(t), bool)]
            ),
            axis=0,
        )

    noise = np.zeros(len(t), bool)
    onset = np.zeros(len(t), bool)
    first = np.zeros(len(t), bool)
    for a, b in r:
        dt = t - a
        noise |= (dt > EPS) & (dt <= 0.5 + EPS)
    for a in start:
        dt = t - a
        onset |= (dt > EPS) & (dt <= 0.5 + EPS)
        first |= (dt > EPS) & (dt <= 1.0 + EPS)
    return np.stack([hit(0.10), hit(0.30), hit(0.975), noise, onset, first], 1).astype(
        "f"
    )


class Stream:
    def __init__(self, p, read=raw, train=False):
        if train and p not in TRAIN:
            raise ValueError("training only")
        self.part = p
        n, c, x = read(p)
        self.n = n
        self.c = c
        self.x = torch.from_numpy(x)
        self.s = c.cumsum() - c
        self.ids = np.arange(len(n))
        if c.sum() != len(x) or not np.isfinite(x).all():
            raise ValueError("input order")
        self.labels = None
        if train:
            self.ids = np.flatnonzero(usable(p, strict=True))
            ann = refs(p)
            y = np.concatenate(
                [label(ns, t["broad"]) for ns, t in zip(n, ann, strict=True)]
            )
            if y.shape != (len(x), 6):
                raise ValueError("label grid")
            self.labels = torch.from_numpy(y)

    def fit(self, rng):
        ii = np.concatenate(
            [
                self.s[i] + rng.choice(self.c[i], size=min(8, self.c[i]), replace=False)
                for i in self.ids
            ]
        )
        return self.x[ii]

    def batches(self, rng=None):
        order = self.ids.copy()
        perturb = np.zeros(len(order))
        if rng is not None:
            perturb = rng.uniform(-0.35, 0.35, len(order))
            rng.shuffle(order)
        order = order[np.argsort(self.c[order] * (1.0 + perturb), kind="stable")]
        rows = []
        pos = 0
        while pos < len(order):
            j = pos + 1
            width = self.c[order[pos]]
            while j < min(pos + 32, len(order)):
                width = max(width, self.c[order[j]])
                if width * (j - pos + 1) > 3000:
                    break
                j += 1
            rows.append(order[pos:j])
            pos = j
        if rng is not None:
            rng.shuffle(rows)
        return rows

    def take(self, ids):
        n = self.c[ids]
        cols = np.arange(n.max())
        good = cols < n[:, None]
        rows = (self.s[ids, None] + cols) * good
        mask = torch.from_numpy(good)[:, :, None]
        x = self.x[rows]
        y = None if self.labels is None else self.labels[rows]
        return x, mask, y


class CausalBlock(nn.Module):
    def __init__(self, h, dilation):
        super().__init__()
        self.pre = nn.LayerNorm(h)
        self.width = dilation * 2
        self.kernel = nn.Conv1d(h, h * 2, 3, dilation=dilation)
        self.project = nn.Sequential(nn.Dropout(0.16), nn.Linear(h, h))

    def forward(self, x):
        z = F.pad(self.pre(x).transpose(1, 2), (self.width, 0))
        a, b = self.kernel(z).transpose(1, 2).chunk(2, dim=-1)
        return x + self.project(a * torch.sigmoid(b))


class Net(nn.Module):
    def __init__(self, m, s, kind="full", h=80):
        super().__init__()
        self.register_buffer("mu", m)
        self.register_buffer("scale", s)
        self.main = nn.Sequential(
            nn.Dropout(0.13), nn.Linear(len(m), h), nn.LayerNorm(h), nn.GELU()
        )
        self.skip = nn.Linear(min(20, len(m)), h)
        self.stack = nn.Sequential(
            *(CausalBlock(h, d) for d in (1, 2, 4) if kind != "frame")
        )
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(0.12), nn.Linear(h, 6))

    def forward(self, x):
        z = ((x - self.mu) / self.scale).clamp(-7.0, 7.0)
        h = self.main(z) + self.skip(z[:, :, : self.skip.in_features])
        return self.head(self.stack(h))


def loss(z, y, mask, kind):
    weight = z.new_tensor([0.8, 1.2, 0.60, 0.7, 1.25, 0.55])
    a = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    # Very little evidence is audible in the first 100 ms after onset.
    # Include these ticks without making their labels deterministic targets.
    if kind == "early":
        weight = z.new_tensor([0.6, 0.9, 0.25, 1.2, 1.6, 1.0])
        a = a * (1.0 + 0.7 * y)
    elif kind == "focus":
        a = a * (0.45 + (z.sigmoid() - y).abs().detach())
    base = (a * mask * weight).sum() / (mask.sum() * weight.sum())
    if kind == "early":
        # Per-group pressure to produce at least one confident early score.
        out = 0.4 * z[:, :, 1] + 0.25 * z[:, :, 3] + 0.35 * z[:, :, 4]
        positive = (y[:, :, 4] > 0) & mask[:, :, 0]
        begin = positive & ~F.pad(positive[:, :-1], (1, 0))
        ids = torch.cumsum(begin.flatten().long(), 0).reshape(begin.shape)
        if begin.any():
            vals = out[positive]
            idx = ids[positive] - 1
            high = z.new_full((int(begin.sum()),), -torch.inf)
            high = high.scatter_reduce(0, idx, vals, "amax", include_self=True)
            base = base + 0.05 * F.softplus(-high).mean()
    return base


def check(net):
    net.eval()
    x = torch.randn(2, 41, len(net.mu))
    x = x * net.scale + net.mu
    other = x.clone()
    other[:, 19:] = x[:, 19:] * -1.0
    with torch.no_grad():
        a = net(x)
        b = net(other)
        c = net(x[:, :19].contiguous())
        short = net(x[:, 4:19].contiguous())
        before = (a[:, :19] - b[:, :19]).abs().max().item()
        cutoff = (a[:, :19] - c).abs().max().item()
        tail = (a[:, 18] - short[:, -1]).abs().max().item()
    if max(before, cutoff, tail) > 1.0e-4:
        raise ValueError("future information")
    return [before, cutoff, tail]
