"""Symmetric track attention. Local shifts must never cross a recording."""

from pathlib import Path

import numpy as np
import torch
from clean14 import usable
from learn13 import truth
from learner14 import BASE, columns
from torch import nn
from torch.nn import functional as F
from views27 import load

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
PARTS = {"b39": ["strong"], "w39": ["room"], "w39more": ["room", "animal", "extra"]}
MODES = ["raw", "max", "attend", "tracks", "guard", "only"]
WIDTH = 118


def data(p, train=False):
    if train and p not in {a for ps in PARTS.values() for a in ps}:
        raise ValueError("training only")
    q, g, st = load(p)
    lens = np.diff(np.r_[st, len(q)])
    ok = usable(p) if train else np.ones(len(st), dtype=bool)
    use = ok[g]
    x = columns(p, BASE)[use]
    if not np.isfinite(x).all():
        raise ValueError("main scores")
    v = q[use, :9].astype("f")
    z = np.sqrt(v[:, :, :110].clip(0, 1)) * 3.0
    a = v[:, :, 110:]
    rel = a - a[:, 0:1]
    f = np.concatenate([z, (a + 4) / 3.0, rel / 3.0], -1).clip(-5, 5)
    if f.shape != (int(use.sum()), 9, WIDTH) or lens[ok].sum() != len(f):
        raise ValueError("input")
    if not train:
        return x, f, lens[ok]
    y = truth(p)
    hit = truth(p, "dog")
    # An annotated tail can start after the final full window. The auxiliary
    # task predicts whether any of the scored windows is positive.
    visible = np.maximum.reduceat(y, st)
    if (visible & ~hit).any():
        raise ValueError("window without recording event")
    print(p, "tail positives", int((hit & ~visible & ok).sum()), flush=True)
    w = np.ones(len(g), "f")
    if p == "extra":
        w *= np.where(hit[g], 0.8, 0.24)
    if p == "animal":
        w *= 0.63
    return x, f, lens[ok], np.column_stack((y, visible[g], w))[use].astype("f")


def nearby(h, mask):
    # h [B, T, ...]
    h = h * mask.reshape(*mask.shape, *([1] * (h.ndim - 2)))
    fill = h[:, :1] * 0.0
    return torch.cat(
        [torch.cat([fill, h[:, :-1]], 1), h, torch.cat([h[:, 1:], fill], 1)], -1
    )


class Sources(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.core = nn.Sequential(
            nn.Dropout(0.22), nn.Linear(d, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.stream = nn.Sequential(
            nn.Linear(WIDTH, 48), nn.GELU(), nn.Linear(48, 32), nn.LayerNorm(32)
        )
        self.track = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 32))
        self.query = nn.Linear(128, 32)
        self.select = nn.Linear(32, 1)
        self.gate = nn.Sequential(nn.Linear(192, 40), nn.GELU(), nn.Linear(40, 1))
        self.stem = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(288 + 96, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.24),
            nn.Linear(96, 64),
        )
        self.time = nn.Sequential(
            nn.Linear(192, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.18)
        )
        self.local = nn.Linear(64, 1)
        self.event = nn.Linear(128, 1)
        self.signal = nn.Linear(64, 1)

    def forward(self, main, q, mask):
        h = self.core(main)
        if self.mode == "only":
            h = h * 0.0
        v = self.stream(q)
        raw = v[:, :, 0]
        t = v[:, :, 1:]
        if self.mode in ("tracks", "guard", "only"):
            t = t + self.track(nearby(t, mask))
        prompt = self.query(torch.cat([h, raw], -1))[:, :, None, :]
        att = self.select(torch.tanh(prompt + t))
        a = torch.softmax(att, dim=2)
        peak = t.amax(2)
        avg = (t * a).sum(2) if self.mode != "max" else t.mean(2)
        feat = self.stem(torch.cat([peak, avg], -1))
        if self.mode == "guard":
            trust = torch.sigmoid(self.gate(torch.cat([h, raw, feat], -1)))
            feat = feat * trust
        if self.mode == "raw":
            feat = feat * 0.0
        u = self.head(torch.cat([nearby(h, mask), raw, feat], -1))
        r = u + self.time(nearby(u, mask))
        score = self.local(r).squeeze(-1)
        mean = (mask[:, :, None] * r).sum(1) / mask.sum(1, keepdim=True)
        top = r.masked_fill(~mask[:, :, None], -1e4).amax(1)
        clip = self.event(torch.cat([mean, top], -1))
        return score, clip, self.signal(feat).squeeze(-1)


def loss(net, q, y, mask):
    pred, clip, aux = q
    a, b, w = y.unbind(-1)

    def term(x):
        return ((F.softplus(x) - x * a) * w * mask).sum() / (w * mask).sum().clamp_min(
            0.1
        )

    f = F.binary_cross_entropy_with_logits(clip, b[:, :1], weight=w[:, :1])
    return term(pred) + 0.20 * f + (0.22 * term(aux) if net.mode == "guard" else 0.0)


def proof():
    torch.set_num_threads(1)
    torch.manual_seed(3907)
    x = torch.randn(3, 12, 100)
    v = torch.randn(3, 12, 9, WIDTH)
    mask = torch.arange(12)[None, :] < torch.tensor([[12], [7], [4]])
    perm = torch.cat([torch.tensor([0]), torch.randperm(8) + 1])
    for mode in MODES:
        net = Sources(100, mode).eval()
        z = net(x, v, mask)
        a = net(x, v[:, :, perm], mask)
        dx = max(float((p - r).abs().max().detach()) for p, r in zip(z, a, strict=True))
        u = net(x[1:2, :7], v[1:2, :7], mask[1:2, :7])
        pad = float((z[0][1, :7] - u[0][0]).abs().max().detach())
        diff = float(
            (z[0] - net(x, torch.cat([v[:, :, :1], v[:, :, 1:] * 0.0], 2), mask)[0])
            .abs()
            .max()
            .detach()
        )
        print(mode, dx, pad, diff, flush=True)
        if dx > 1e-5 or pad > 1e-5 or ((mode == "raw") != (diff == 0.0)):
            raise ValueError("symmetry or padding")


if __name__ == "__main__":
    proof()
