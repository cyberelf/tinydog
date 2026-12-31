"""Matched temporal encoders with type-aware auxiliary and mixture objectives."""

import numpy as np
import torch
from cache11 import CACHE
from cells25 import layout
from clean14 import usable
from model25 import Block
from torch import nn
from torch.nn import functional as F
from train25 import source

MODES = ["base", "aux", "rare", "split", "coupled", "weighted"]


def prepare(c, device):
    pack, n, w, mu, sd = source(c, device)
    pieces = []
    for p in c["parts"]:
        y = np.load(CACHE / p / "types31.npy")
        good = np.repeat(usable(p), layout(p)[2])
        pieces.append(y[good])
    y = torch.from_numpy(np.concatenate(pieces)).to(device)
    if not torch.equal(y.any(-1), pack[:, -6:-3] > 0):
        raise ValueError("target union")
    k = 2 if c["dev"] == "valid" else 4
    y = y[:, :, :k].float()
    count = (y[:, 2] * pack[:, -1:]).sum(0)
    weights = (count.mean() / count.clamp_min(1.0)).sqrt().clamp(0.5, 3.0)
    weights *= count.sum() / ((count * weights).sum()).clamp_min(1.0)
    return torch.cat([pack, y.flatten(1)], -1), n, w, mu, sd, weights


class Network(nn.Module):
    def __init__(self, d, mode, k, h=72):
        super().__init__()
        self.load = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())
        self.drop = nn.Dropout1d(0.20)
        self.seq = nn.ModuleList([Block(h, j, 0.23) for j in (1, 2, 4, 1, 8)])
        self.norm = nn.LayerNorm(h)
        self.direct = nn.Linear(h, 3)
        self.types = nn.Linear(h, 3 * k)
        self.mode = mode
        self.k = k

    def forward(self, x, mask):
        m = mask[:, :, None]
        h = self.load(self.drop(x.transpose(1, 2)).transpose(1, 2)) * m
        for layer in self.seq:
            h = layer(h, m)
        h = self.norm(h)
        r = self.direct(h)
        s = self.types(h).view(*r.shape, self.k)
        b = s.logsumexp(-1)
        q = (
            b
            if self.mode == "split"
            else (0.5 * b + 0.5 * r if self.mode == "coupled" else r)
        )
        return q, s, r


def cost(net, output, y, mask, w, balance):
    q, s, r = output
    gold = y[:, :, :3]
    valid = y[:, :, 3:6] * mask[:, :, None]
    types = y[:, :, 6:].reshape(*gold.shape, net.k)
    mass = types.sum(-1).clamp_min(1.0)
    mixture = types / mass[:, :, :, None]
    correct = (mixture * balance).sum(-1) + (1.0 - gold)
    weights = valid * w[:, None, None] * y.new_tensor([0.45, 0.55, 1.0])
    if net.mode in ["weighted", "rare"]:
        weights = weights * correct

    def bce(z):
        return F.softplus(z) - gold * z

    if net.mode in ["base", "weighted"]:
        loss = bce(r)
    elif net.mode in ["aux", "rare"]:
        # Overlapping subtypes are both positive, never counted twice in gold.
        aux = (F.softplus(s) - types * s).sum(-1)
        loss = bce(r) + 0.45 * aux
    else:
        # Soft type targets distribute one unit of mass across all present subtypes.
        # The shared background logit is fixed at zero.
        joint = bce(s.logsumexp(-1)) - (F.log_softmax(s, -1) * mixture).sum(-1)
        loss = (
            joint if net.mode == "split" else 0.6 * joint + 0.4 * bce(r) + 0.35 * bce(q)
        )
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)
