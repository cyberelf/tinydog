"""Multi-task 100 ms timing and recording attention for two classes of canine sound."""

import numpy as np
import torch
from basis83 import DIMS, read
from cache11 import CACHE
from cells25 import layout, target
from clean14 import usable
from fit12 import boundaries
from torch import nn
from torch.nn import functional as F

MODES = {"plain", "types", "attention", "brief", "hard", "vocal", "base"}
SEEDS = (8309, 8317)


class Recordings:
    def __init__(self, p, training=False):
        self.x = torch.from_numpy(np.array(read(p), dtype="f"))
        _, self.samples, self.n, self.start = layout(p)
        self.windows = np.bincount(boundaries(p)[0])
        self.train = training
        if training:
            if p != "strong":
                raise ValueError("unseen source")
            self.use = np.flatnonzero(usable(p))
            a = np.load(CACHE / p / "types31.npy")[:, :, :2]
            y = target(p)
            if not np.array_equal(y[:, :3], a.any(-1)):
                raise ValueError("union")
            d = np.concatenate([y[:, :3, None], a], -1).reshape(len(y), 9)
            self.y = torch.from_numpy(np.column_stack([d, y[:, 3:]]).astype("f"))
        else:
            self.use = np.arange(len(self.n))

    def batches(self, rng=None, limit=2800, size=44):
        key = self.n.copy()
        if rng is not None:
            key = key * rng.uniform(0.75, 1.25, len(key))
        order = self.use[np.argsort(key[self.use], kind="stable")]
        out = []
        j = 0
        while j < len(order):
            step = min(size, len(order) - j)
            while step > 1 and step * self.n[order[j : j + step]].max() > limit:
                step -= 1
            out.append(order[j : j + step])
            j += step
        if rng is not None:
            rng.shuffle(out)
        return out

    def pull(self, ids, pad=0):
        ns = self.n[ids]
        t = np.arange(ns.max() + pad)
        m = t[None, :] < ns[:, None]
        ix = torch.from_numpy(
            self.start[ids, None] + np.minimum(t[None, :], ns[:, None] - 1)
        )
        x = self.x[ix]
        return x, torch.from_numpy(m), self.y[ix] if self.train else None


def offset(a, k):
    if k == 0:
        return a
    if abs(k) >= a.size(1):
        return torch.zeros_like(a)
    if k > 0:
        return F.pad(a[:, k:], (0, 0, 0, k))
    return F.pad(a[:, :k], (0, 0, -k, 0))


class Mix(nn.Module):
    def __init__(self, d, step):
        super().__init__()
        self.step = step
        self.layers = nn.Sequential(
            nn.Linear(3 * d, 2 * d), nn.GLU(-1), nn.Dropout(0.16), nn.Linear(d, d)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        w = self.norm(x) * mask
        return (
            x
            + self.layers(
                torch.cat([offset(w, -self.step), w, offset(w, self.step)], 2)
            )
        ) * mask


class Net(nn.Module):
    def __init__(self, mode, h=72):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.active = list(DIMS)
        if mode == "base":
            self.active = ["base"]
        if mode == "vocal":
            self.active = ["speech", "wav", "omni"]
        self.enc = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(DIMS[k], h), nn.LayerNorm(h), nn.GELU())
                for k in self.active
            }
        )
        self.pool = nn.ModuleDict({k: nn.Linear(h, 1) for k in self.active})
        self.merge = nn.Sequential(
            nn.Linear(h * len(self.active), h), nn.LayerNorm(h), nn.GELU()
        )
        self.temporal = nn.ModuleList(Mix(h, k) for k in (1, 3, 1))
        self.bag = nn.Linear(h, 6)
        self.scale = nn.Sequential(
            nn.Linear(h * 3, 92), nn.GELU(), nn.Dropout(0.17), nn.Linear(92, 9)
        )
        self.dropout = nn.Dropout1d(0.25)
        self.norm = nn.LayerNorm(h)

    def forward(self, x, m):
        live = m[:, :, None]
        a = self.dropout(x.transpose(1, 2)).transpose(1, 2)
        chunks = dict(zip(DIMS, a.split(list(DIMS.values()), -1), strict=True))
        parts = [self.enc[k](chunks[k]) for k in self.active]
        if self.mode in ("plain", "types", "base"):
            v = self.merge(torch.cat(parts, -1))
        else:
            d = torch.cat(
                [self.pool[k](u) for k, u in zip(self.active, parts, strict=True)], -1
            )
            if self.training:
                d = d.masked_fill(
                    torch.rand((len(d), 1, len(parts)), device=d.device) < 0.14, -6
                )
            a = d.softmax(-1) * len(parts)
            v = self.merge(
                torch.cat([u * a[:, :, i : i + 1] for i, u in enumerate(parts)], -1)
            )
        v = v * live
        for op in self.temporal:
            v = op(v, live)
        v = self.norm(v) * live
        evidence, weight = self.bag(v).chunk(2, -1)
        attention = weight.masked_fill(~live, -1e4).softmax(1)
        score = (attention * evidence).sum(1)

        # Pool forward intervals of 0.5 s and 1 s with explicit recording boundaries.
        def mean(k):
            z = F.pad(v.cumsum(1), (0, 0, 1, 0))
            w = F.pad(m.float().cumsum(1), (1, 0))
            stop = (torch.arange(m.shape[1], device=m.device) + k).clamp_max(m.shape[1])
            n = (w[:, stop] - w[:, :-1]).clamp_min(1.0)
            return (z[:, stop] - z[:, : m.shape[1]]) / n.unsqueeze(-1)

        out = self.scale(torch.cat([v, mean(5), mean(10)], -1)).reshape(*m.shape, 3, 3)
        return out, score


def loss(net, x, m, y):
    z, bag = net(x, m)
    valid = y[:, :, 9:] * m[:, :, None]
    labels = y[:, :, :9].reshape(*m.shape, 3, 3)
    whole = (labels[:, :, 0, :] * m[:, :, None]).amax(1)
    subtype = net.mode != "plain"
    cw = x.new_tensor([1.0, 0.38, 0.65] if subtype else [1.0, 0.0, 0.0])
    sw = x.new_tensor([0.42, 0.52, 1.0])
    unit = F.binary_cross_entropy_with_logits(z, labels, reduction="none")
    if net.mode == "hard":
        unit = unit * (0.2 + (1 - (-unit).exp()).detach())
    terms = (unit * cw).sum(-1) * sw * valid
    mass = (sw * valid).sum((1, 2)).clamp_min(1.0)
    per = terms.sum((1, 2)) / mass
    overall = (
        F.binary_cross_entropy_with_logits(bag, whole, reduction="none") * cw
    ).sum(-1)
    if net.mode in ("brief", "hard"):
        weight = (45.0 / m.sum(1).float()).sqrt().clamp(0.7, 1.7)
        return ((per + 0.64 * overall) * weight).mean()
    return 0.45 * per.mean() + 0.55 * terms.sum() / mass.sum() + 0.35 * overall.mean()


@torch.no_grad()
def predict(net, data):
    net.eval()
    windows = [None] * len(data.n)
    scene = np.empty((len(windows), 3), dtype="f")
    if len(data.use) != len(windows):
        raise ValueError("inference only")
    for ids in data.batches(limit=5200):
        x, m, _ = data.pull(ids)
        z, b = net(x, m)
        scene[ids] = b.numpy()
        for a, i in enumerate(ids):
            windows[i] = z[a, ::5, 2, :][: data.windows[i]].numpy().copy()
    pred = np.vstack(windows)
    if (
        len(pred) != data.windows.sum()
        or not np.isfinite(pred).all()
        or not np.isfinite(scene).all()
    ):
        raise ValueError("score")
    return pred, scene
