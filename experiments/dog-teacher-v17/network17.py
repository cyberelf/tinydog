"""A 20 ms dense predictor with separate tasks for dog vocalizations and domestic sounds."""

import torch
from torch import nn
from torch.nn import functional as F


class Cell(nn.Module):
    def __init__(self, h, d, p):
        super().__init__()
        self.d = d
        self.norm = nn.LayerNorm(h)
        self.map = nn.Linear(h * 3, h * 2)
        self.back = nn.Sequential(nn.GELU(), nn.Dropout(p), nn.Linear(h * 2, h))

    def forward(self, x, m):
        z = self.norm(x) * m
        d = self.d
        z = torch.cat(
            [F.pad(z[:, :-d], (0, 0, d, 0)), z, F.pad(z[:, d:], (0, 0, 0, d))], -1
        )
        return (x + 0.55 * self.back(self.map(z))) * m


def future(z, d):
    return F.pad(z[:, d:], (0, 0, 0, d))


class Clock(nn.Module):
    def __init__(self, h=80, p=0.21, use_raw=True, dilations=(1, 2, 4, 8), features=0):
        super().__init__()
        self.drop = nn.Dropout1d(p)
        self.tag = nn.Sequential(nn.Linear(252, h), nn.LayerNorm(h), nn.GELU())
        self.raw = (
            nn.Sequential(nn.Linear(304, h // 2), nn.LayerNorm(h // 2), nn.GELU())
            if use_raw
            else None
        )
        self.transfer = (
            nn.Sequential(nn.Linear(features, h), nn.LayerNorm(h), nn.GELU())
            if features
            else None
        )
        self.start = nn.Linear(
            h + (h // 2 if use_raw else 0) + (h if features else 0), h
        )
        self.net = nn.ModuleList([Cell(h, d, p) for d in dilations])
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU())
        self.edge = nn.Linear(h // 2, 32)
        self.state = nn.Sequential(
            nn.Linear(5 * 32, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 22)
        )

    def forward(self, x, mask):
        m = mask.unsqueeze(-1)
        x = self.drop(x.transpose(1, 2)).transpose(1, 2)
        views = [self.tag(x[:, :, :252])]
        if self.raw is not None:
            views.append(self.raw(x[:, :, 252:556]))
        if self.transfer is not None:
            views.append(self.transfer(x[:, :, 556:]))
        v = self.start(torch.cat(views, -1)) * m
        for cell in self.net:
            v = cell(v, m)
        z = (self.out(v) * m).reshape(len(x), 2 * x.shape[1], -1)
        z = self.edge(z) * m.expand(-1, -1, 2).reshape(len(x), -1, 1)
        zs = torch.cat([z] + [future(z, k) for k in (5, 13, 25, 49)], -1)
        return self.state(zs).reshape(len(x), -1, 2, 11)


def select(z, policy):
    return z[:, :, 0] * (1 - policy) + z[:, :, 1] * policy


def objective(z, target, weight, policy, aux=0.18, focus=0.0, edge=0.0):
    # [cell,0.1,0.5,1,speech,cat,bark,rough,pant,original,generic]
    scores = select(z, policy)
    y = torch.cat([target[:, :, :10], target[:, :, 14:]], 2)
    live = target[:, :, 10:14]
    auxmask = live[:, :, 2:3] * (1.0 - policy)
    masks = torch.cat([live, auxmask.expand(-1, -1, 7)], -1)
    scales = z.new_tensor([0.25, 0.23, 0.42, 1.0, aux, aux, aux, aux, aux, aux, aux])
    w = masks * weight * scales
    if edge > 0:
        d = (y[:, :, 3:4] - future(y[:, :, 3:4], 4)).abs()
        u = (y[:, :, 3:4] - F.pad(y[:, :-4, 3:4], (0, 0, 4, 0))).abs()
        w = w * (1.0 + edge * torch.maximum(d, u))
    loss = F.binary_cross_entropy_with_logits(scores, y, reduction="none")
    if focus > 0:
        loss = loss * (1.0 - (-loss).exp()).clamp(min=1e-4).pow(focus)
    return (loss * w).sum() / w.sum().clamp(min=1.0)
