"""Temporal classifiers for a target second inside a two-second feature span."""

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import ROOT
from safetensors.torch import load_file
from torch import nn


# Sample the encoder's 40 ms frames at the centres of 50 bins in [-0.5 s, 1.5 s).
# Off-grid centres lie halfway between successive encoder frames.
def aligned(x, ix, lengths):
    block = ix[:, 0].astype(np.int64)
    steps = np.rint(25 * (ix[:, 1:2] - 1)).astype("i") + 2 * np.arange(50)[None]
    j = steps // 2
    q = torch.as_tensor(j.clip(0, 249))
    b = torch.as_tensor(block, dtype=torch.long)
    first = x[b[:, None], q].float()
    other = x[b[:, None], torch.as_tensor((j + 1).clip(0, 249))].float()
    mid = (
        first
        + (other - first)
        * torch.as_tensor((steps % 2) * 0.5, dtype=torch.float32)[:, :, None]
    )
    mask = (steps >= 0) & ((steps + 1) * 320 < lengths[block, None])
    return mid, torch.from_numpy(mask)


def bins(left, right, n):
    edges = np.linspace(left, right, n + 1)
    a = np.arange(50)[None] * 0.04 - 0.50
    v = (np.minimum(a + 0.04, edges[1:, None]) - np.maximum(a, edges[:-1, None])).clip(
        0
    )
    return torch.tensor(v / v.sum(axis=1, keepdims=True), dtype=torch.float32)


class Temporal(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        h = 80
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("inv", torch.ones(width))
        self.register_buffer("frame", bins(0, 1, 25))
        self.register_buffer(
            "bank",
            torch.cat(
                [bins(0, 1, 4), bins(0, 1, 2), bins(0, 1, 1), bins(-0.5, 1.5, 1)], 0
            ),
        )
        self.proj = nn.Linear(width, h)
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(0.30)
        self.local = nn.Linear(h * 3, h)
        self.post = nn.LayerNorm(h)
        self.logit = nn.Linear(h, 1)
        self.merge = nn.Sequential(
            nn.Linear(h * 2, h), nn.SiLU(), nn.Dropout(0.25), nn.Linear(h, 1)
        )
        self.context = nn.Sequential(
            nn.Linear(h * 3, h), nn.SiLU(), nn.Dropout(0.25), nn.Linear(h, 1)
        )

    def forward(self, x, mask):
        x = ((x - self.mean) * self.inv).clamp(-6, 6)
        if self.training:
            x = x * F.dropout(torch.ones_like(x[:, :1]), 0.27, True)
        z = F.silu(self.norm(self.proj(x))) * mask.unsqueeze(-1)
        if self.kind == "plain":
            z = self.frame @ z
        pad = F.pad(z, (0, 0, 1, 1))
        h = F.silu(
            self.post(
                z + self.local(self.drop(torch.cat([pad[:, :-2], z, pad[:, 2:]], -1)))
            )
        )
        if self.kind == "plain":
            step = self.logit(self.drop(h)).squeeze(-1)
            score = 0.84 * step.amax(-1) + 0.16 * step.mean(-1)
            return score, step, None
        h = h * mask.unsqueeze(-1)
        center = self.frame @ h
        step = self.logit(self.drop(center)).squeeze(-1)
        # The same classifier sees four quarters, two halves and the whole second.
        scales = self.bank @ h
        wide = scales[:, 7]
        short = self.merge(
            torch.cat([scales[:, :7], scales[:, 6:7].expand(-1, 7, -1)], -1)
        ).squeeze(-1)
        local = self.context(
            torch.cat((center.amax(1), scales[:, 6], wide), -1)
        ).squeeze(-1)
        score = (
            0.44 * step.amax(1)
            + 0.06 * step.mean(1)
            + 0.15 * short[:, :4].amax(1)
            + 0.10 * short[:, 4:6].amax(1)
            + 0.08 * short[:, 6]
            + 0.17 * local
        )
        return score, step, torch.cat([short, local[:, None]], 1)


def load_head(name):
    ck = load_file(str(ROOT / "weights" / (name + ".safetensors")))
    net = Temporal(ck["mean"].numel(), name.split("_", 1)[1])
    net.load_state_dict(ck)
    return net.eval()


@torch.inference_mode()
def predict(net, x, ix, lengths, bs=192):
    out = []
    for i in range(0, len(ix), bs):
        a, b = aligned(x, ix[i : i + bs], lengths)
        out.append(net(a, b)[0].numpy())
    return np.concatenate(out)
