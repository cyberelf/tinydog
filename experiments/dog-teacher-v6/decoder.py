"""Fine-grained timing with shared dilated temporal layers and a separate background task."""

import numpy as np
import torch
from audio4 import M
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, step):
        super().__init__()
        self.step = step
        self.conv = nn.Linear(3 * width, width)
        self.act = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.15))

    def forward(self, x):
        d = self.step
        s = F.pad(x, (0, 0, d, d))
        a = self.conv(torch.cat((s[:, : -2 * d], x, s[:, 2 * d :]), -1))
        return self.act(a) + x


class Decoder(nn.Module):
    """Runs on one 40 ms embedding stream. Predict each 20 ms bin and each half-second."""

    def __init__(self, special=False):
        super().__init__()
        self.special = special
        width = 80
        self.register_buffer("mu", torch.zeros(788))
        self.register_buffer("scale", torch.ones(788))
        self.proj = nn.Linear(788, width)
        self.extra = nn.Linear(10, width) if special else None
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            Block(width, 1),
            Block(width, 3),
            Block(width, 7),
            Block(width, 1),
        )
        self.up = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.SiLU())
        self.local = nn.Sequential(nn.Dropout(0.15), nn.Linear(48, 3))
        self.segment = nn.Sequential(
            nn.Linear(48 * 4, 64), nn.SiLU(), nn.Dropout(0.17), nn.Linear(64, 1)
        )

    def forward(self, x, side=None):
        inp = ((x.float() - self.mu) * self.scale).clamp(-5.0, 5.0)
        inp = inp * F.dropout(torch.ones_like(inp[:, :1]), 0.27, self.training)
        h = self.proj(inp)
        if self.special:
            h = h + self.extra(side.float().clamp(-10, 10) / 3)
        v = self.up(self.layers(h)).reshape(len(x), 20, 25, 48)
        logits = self.local(v.flatten(1, 2))
        frame = logits[:, :, 0].reshape(-1, 20, 25)
        avg = v.mean(2)
        spread = F.pad(avg, (0, 0, 1, 1))
        delta = avg - (spread[:, :-2] + spread[:, 2:]) * 0.5
        rim = (v[:, :, :3] + v[:, :, -3:]).mean(2) * 0.5
        seg = self.segment(torch.cat([avg, v.amax(2), delta, rim], -1)).squeeze(-1)
        half = 0.51 * frame.amax(2) + 0.39 * seg + 0.10 * frame.mean(2)
        # Soft maximum with two independently supervised half-window candidates.
        score = torch.logaddexp(half[:, 1:], half[:, :-1])
        return score, half, logits


def restore(name, device="cpu"):
    m = Decoder("special" in name)
    m.load_state_dict(load_file(str(M / (name + ".safetensors"))))
    return m.to(device).eval()


def aligned_side(x):
    # 156 evenly-spaced expert frames to 250 audio embedding positions.
    from scipy.interpolate import interp1d

    return interp1d(
        (np.arange(156) + 0.5) / 156,
        x,
        axis=1,
        bounds_error=False,
        fill_value=(x[:, 0, :], x[:, -1, :]),
    )((np.arange(250) + 0.5) / 250).astype("f")
