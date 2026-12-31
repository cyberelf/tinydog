"""Matched temporal networks with different interval semantics."""

import torch
from lattice25 import crf, hazard, neighbors
from torch import nn
from torch.nn import functional as F


def offset(x, k):
    if not k:
        return x
    if k > 0:
        return torch.cat([x[:, k:], torch.zeros_like(x[:, :k])], 1)
    return torch.cat([torch.zeros_like(x[:, k:]), x[:, :k]], 1)


class Block(nn.Module):
    def __init__(self, h, k, p):
        super().__init__()
        self.pre = nn.LayerNorm(h)
        self.kernel = nn.Sequential(
            nn.Linear(3 * h, 2 * h), nn.GLU(), nn.Dropout(p), nn.Linear(h, h)
        )
        self.k = k

    def forward(self, x, mask):
        y = self.pre(x) * mask
        return (
            x + self.kernel(torch.cat([offset(y, -self.k), y, offset(y, self.k)], -1))
        ) * mask


class Network(nn.Module):
    def __init__(self, d, kind, h=72):
        super().__init__()
        self.kind = kind
        self.load = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())
        self.seq = nn.ModuleList([Block(h, k, 0.23) for k in (1, 2, 4, 1, 8)])
        self.proj = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 6))
        self.drop = nn.Dropout1d(0.20)

    def forward(self, obs, mask):
        m = mask[:, :, None]
        if self.training:
            obs = self.drop(obs.transpose(1, 2)).transpose(1, 2)
        x = self.load(obs) * m
        for layer in self.seq:
            x = layer(x, m)
        z = self.proj(x)
        raw = z[:, :, :3]
        if self.kind == "direct":
            return raw, None, raw
        if self.kind == "hazard":
            out, edges = hazard(z[:, :, 3:], mask)
        elif self.kind == "crf":
            out, edges = crf(z[:, :, 3:], mask)
        else:
            raise ValueError(self.kind)
        return out, edges, raw


def criterion(outputs, gold, weight, mask):
    out, edge, direct = outputs
    y = gold[:, :, :3]
    valid = gold[:, :, 3:] * mask[:, :, None] * weight[:, None, None]
    scale = valid.new_tensor([0.45, 0.55, 1.0])
    w = valid * scale

    def loss(z):
        cost = F.softplus(z) - z * y
        return (cost * w).sum() / w.sum().clamp_min(1.0)

    if edge is None:
        return loss(out)
    prev = neighbors(y[:, :, 0])
    now = y[:, :, 0]
    move = torch.stack([1 - prev, prev], -1)
    hit = torch.stack([now, 1 - now], -1)
    m = move * valid[:, :, :1]
    z = edge.clamp(1.0e-6, 1.0 - 1.0e-6)
    transition = -(hit * z.log() + (1.0 - hit) * torch.log1p(-z))
    change = (transition * m).sum() / m.sum().clamp_min(1.0)
    return 0.56 * loss(out) + 0.30 * loss(direct) + 0.28 * change
