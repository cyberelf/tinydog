"""Classify one-second windows, optionally sharing evidence with a distance field."""

import numpy as np
import torch
from cache11 import CACHE
from cells25 import layout
from clean14 import usable
from field33 import GRID, MID
from model25 import Block
from torch import nn
from torch.nn import functional as F
from train25 import source

MODES = ["base", "signed", "scale", "cdf", "edge", "extend", "remove"]


def prepare(c, device):
    pack, n, w, mu, sd = source(c, device)
    target = []
    for p in c["parts"]:
        h = np.load(CACHE / p / "field33.npy")
        good = np.repeat(usable(p), layout(p)[2])
        target.append(h[good])
    r = torch.from_numpy(np.concatenate(target)).to(device)
    if not torch.equal(r[:, 0] > 0, pack[:, -4] > 0):
        raise ValueError("misaligned")
    return torch.cat([pack, r], 1), n, w, mu, sd, torch.tensor(GRID, device=device)


class Net(nn.Module):
    def __init__(self, d, mode, h=72):
        super().__init__()
        self.mode = mode
        self.load = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())
        self.drop = nn.Dropout1d(0.20)
        self.seq = nn.ModuleList([Block(h, j, 0.23) for j in (1, 2, 4, 1, 8)])
        self.norm = nn.LayerNorm(h)
        self.direct = nn.Linear(h, 3)
        self.extra = nn.Linear(h, 2)
        self.hist = nn.Linear(h, len(GRID) + 1)
        self.register_buffer("cuts", torch.from_numpy(GRID.copy()))

    def forward(self, x, m):
        valid = m[:, :, None]
        u = self.load(self.drop(x.transpose(1, 2)).transpose(1, 2)) * valid
        for layer in self.seq:
            u = layer(u, valid)
        u = self.norm(u)
        r = self.direct(u)
        loc, scale = self.extra(u).unbind(-1)
        ordinal = None
        if self.mode == "cdf":
            z = self.hist(u)
            # The score of the union is differentiable and every cut is ordered.
            main = torch.logsumexp(z[:, :, MID + 1 :], -1) - torch.logsumexp(
                z[:, :, : MID + 1], -1
            )
            p = z.softmax(-1)[:, :, 1:].flip(-1).cumsum(-1).flip(-1)
            ordinal = torch.logit(p, eps=1.0e-6)
        elif self.mode == "scale":
            sigma = 0.025 + F.softplus(scale - 1.8)
            ordinal = (loc[:, :, None] - self.cuts) / sigma[:, :, None]
            main = ordinal[:, :, MID]
        else:
            main = r[:, :, 2]
        q = torch.cat([r[:, :, :2], main[:, :, None]], -1)
        return q, (loc, ordinal), r


def cost(net, out, gold, mask, w, cuts):
    pred, (loc, logits), r = out
    ok = gold[:, :, 3:6] * mask[:, :, None] * w[:, None, None]
    margin = gold[:, :, {"extend": 7, "remove": 8}.get(net.mode, 6)]
    y = (margin > 0).to(pred.dtype)
    valid = ok[:, :, 2]
    main = F.softplus(pred[:, :, 2]) - y * pred[:, :, 2]
    aux = F.softplus(r[:, :, :2]) - gold[:, :, :2] * r[:, :, :2]
    # Short-horizon targets remain unchanged for the two training ablations.
    if net.mode == "edge":
        main = main * (1.0 + 1.5 * torch.exp(-margin.abs() / 0.13))
    if net.mode == "signed":
        main = main + 0.35 * F.smooth_l1_loss(loc, margin, reduction="none", beta=0.15)
    if logits is not None:
        yq = (margin[:, :, None] > cuts).to(pred.dtype)
        main = main + 0.65 * (F.softplus(logits) - logits * yq).mean(-1)
    wa = ok[:, :, :2] * ok.new_tensor([0.45, 0.55])
    return ((main * valid).sum() + (aux * wa).sum()) / (
        valid.sum() + wa.sum()
    ).clamp_min(1.0)
