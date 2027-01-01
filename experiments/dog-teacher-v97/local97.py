"""A temporal detector whose predicted subframes also supervise exact window decisions."""

import torch
import torch.nn.functional as F
from dataset97 import COLUMNS, labels
from torch import nn


def masked(x, m):
    return x.masked_fill(~m[..., None], 0.0)


class Residual(nn.Module):
    def __init__(self, h, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.conv = nn.Conv1d(h, h, 3, padding=dilation, dilation=dilation, groups=4)
        self.proj = nn.Sequential(
            nn.Linear(h, h * 2), nn.GLU(-1), nn.Dropout(0.13), nn.Linear(h, h)
        )

    def forward(self, x, m):
        u = masked(self.norm(x), m)
        z = self.conv(u.transpose(1, 2)).transpose(1, 2)
        return masked(x + self.proj(z), m)


def pools(z, m):
    # Every fifth training step is a decision at a 0.5 s hop. Mask any synthetic tail.
    u = z.masked_fill(~m[..., None], -1.0e4)
    high = u.unfold(1, 50, 5).amax(-1)
    mean = (
        masked(z, m).unfold(1, 50, 5).sum(-1)
        / m.unfold(1, 50, 5).sum(-1).clamp_min(1)[..., None]
    )
    return high, mean


class Timeline(nn.Module):
    def __init__(self, d, h=80):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Linear(d, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(h, h),
        )
        self.layers = nn.ModuleList([Residual(h, r) for r in (1, 2, 4, 8)])
        self.norm = nn.LayerNorm(h)
        self.frame = nn.Sequential(
            nn.Linear(h, 48), nn.GELU(), nn.Linear(48, 2 * (len(COLUMNS) + 1))
        )
        self.pool = nn.Linear(h, 32)
        self.gate = nn.Linear(h, 1)
        self.file = nn.Sequential(
            nn.Linear(3 * h, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
        self.local = nn.Sequential(
            nn.Linear(4 * 32 + 4, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )

    def forward(self, x, ns):
        mask = torch.arange(x.shape[1], device=x.device)[None] * 640 < ns[:, None]
        exists = torch.arange(2 * x.shape[1], device=x.device)[None] * 320 < ns[:, None]
        if self.training:
            # Drop complete feature channels over time rather than random time spans.
            x = x * F.dropout(torch.ones_like(x[:, :1]), p=0.18, training=True)
            x = x + 0.045 * torch.randn_like(x)
        z = masked(self.seq(masked(x, mask)), mask)
        for block in self.layers:
            z = block(z, mask)
        z = masked(self.norm(z), mask)
        score = self.frame(z).view(len(z), 2 * z.shape[1], len(COLUMNS) + 1)
        y = score[:, :, : len(COLUMNS)]
        # Each frame contributes two 20 ms scores with different learned offsets.
        local = torch.stack([y[:, :, 0], score[:, :, -1]], -1)
        mass = self.gate(z).squeeze(-1) + 0.42 * local[:, :, 0].reshape(
            len(z), -1, 2
        ).mean(2)
        weights = mass.masked_fill(~mask, -1.0e4).softmax(-1)
        focus = (z * weights[:, :, None]).sum(1)
        high = z.masked_fill(~mask[..., None], -1.0e4).amax(1)
        mean = z.sum(1) / mask.sum(1, keepdim=True)
        scene = self.file(torch.cat([mean, high, focus], -1)).squeeze(-1)
        h = self.pool(z).repeat_interleave(2, 1)
        mx, av = pools(h, exists)
        mxs, avs = pools(local, exists)
        # The second head sees the two halves separately and the strongest evidence in one second.
        halves = masked(h, exists).unfold(1, 25, 5).sum(-1)
        count = exists.unfold(1, 25, 5).sum(-1).clamp_min(1)
        halves = halves / count[..., None]
        delta = halves[:, 5:] - halves[:, :-5]
        shift = torch.cat([mx, av, delta, abs(delta), mxs, avs], -1)
        direct = self.local(shift).squeeze(-1)
        return y, scene, direct, mxs[:, :, 0], mxs[:, :, 1]


def bce(z, y):
    return F.binary_cross_entropy_with_logits(z, y.clamp(0, 1), reduction="none")


def mean(x, m):
    return (x * m).sum(1) / m.sum(1).clamp_min(1)


def error(outputs, ns, y, style):
    frame, scene, direct, peak, second = outputs
    m, truth, win, active, bag = labels(ns, y)
    f = mean(bce(frame[:, :, 0], truth), m)
    a = mean(bce(direct, win), active)
    b = mean(bce(peak, win), active)
    c = mean(bce(second, win), active)
    aux = m[:, :, None] & (y[:, :, 1:] >= 0)
    z = (bce(frame[:, :, 1:], y[:, :, 1:]) * aux).sum((1, 2)) / aux.sum(
        (1, 2)
    ).clamp_min(1)
    clip = bce(scene, bag)
    # The label for a one-second interval is the union of 50 20 ms decisions.
    loss = 0.46 * f + 0.43 * a + 0.19 * b + 0.11 * c + 0.15 * clip + 0.12 * z
    if style == "boundaries":
        # Windows that change state across 100 ms have greater impact on the alignment loss.
        edge = (win[:, 1:] != win[:, :-1]) & active[:, 1:]
        diff = direct[:, 1:] - direct[:, :-1]
        direction = win[:, 1:] - win[:, :-1]
        loss += 0.088 * mean(F.softplus(0.42 - direction * diff), edge)
    elif style == "contrast":
        pos = active & (win > 0)
        neg = active & ~pos
        hard = (bce(direct, win) * active).amax(1)
        compare = F.softplus(
            0.5
            + direct.masked_fill(~neg, -1.0e4).amax(1)
            - direct.masked_fill(~pos, 1.0e4).amin(1)
        )
        loss += 0.063 * hard + 0.055 * compare
    elif style != "basic":
        raise ValueError("style")
    return loss.mean()
