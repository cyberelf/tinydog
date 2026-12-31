"""Classify a whole variable-length proposal and learn an auxiliary frame mask."""

import json
from dataclasses import dataclass

import numpy as np
import torch
from frames import CACHE, HOP, SOURCES, SR
from scipy.signal import find_peaks
from torch import nn

STEP = HOP / SR
EMB = 1536
DIM = EMB + 40 + 6 + 76 + 8


@dataclass
class Clip:
    name: str
    samples: int
    x: np.ndarray
    energy: np.ndarray

    @property
    def duration(self):
        return self.samples / SR

    @property
    def n(self):
        return len(self.x)


def matrix(s, energy):
    v = energy.mean(1)
    p = np.percentile(v, 20)
    hi = np.percentile(v, 95)
    extra = np.column_stack(
        [
            v,
            energy.max(1),
            v - p,
            v - hi,
            energy[:, 3] - energy[:, 0],
            np.diff(v, prepend=v[0]),
            np.diff(v, append=v[-1]),
            np.ptp(energy, axis=1),
        ]
    )
    x = np.column_stack(
        [
            s["atst"][:, :768],
            s["passt"][:, :768],
            s["atst"][:, 768:],
            s["passt"][:, 768:],
            s["cp_atst"],
            s["cp_passt"],
            s["mn10"],
            s["mn40"],
            extra,
        ]
    ).astype("f2")
    assert x.shape == (len(v), DIM)
    return x


def clips(part):
    z = CACHE / part
    manifest = json.loads((z / "manifest.json").read_text())["files"]
    n = manifest[-1][-1]
    src = {
        k: np.memmap(z / (k + ".bin"), mode="r", dtype="f2").reshape(n, -1)
        for k in SOURCES
    }
    energy = np.memmap(z / "energy.bin", mode="r", dtype="f").reshape(n, 4)
    for key, length, i, j in manifest:
        e = np.array(energy[i:j])
        x = matrix({a: v[i:j] for a, v in src.items()}, e)
        yield Clip(key, length, x, e.reshape(-1))


def bounds(iv, n):
    # A frame is included when it overlaps with positive duration.
    a, b = iv
    l = min(n - 1, max(0, int(np.floor(a / STEP + 1e-7))))
    r = max(l + 1, min(n, int(np.ceil(b / STEP - 1e-7))))
    return l, r


def peaks(clip):
    v = clip.energy[: max(1, int(np.ceil(clip.duration * 100)))]
    noise = np.percentile(v, 20)
    pk = (
        find_peaks(
            np.r_[v[0] - 9, v, v[-1] - 9],
            height=max(noise + 8, -65.0),
            prominence=8,
            distance=18,
        )[0]
        - 1
    )
    out = []
    for j, p in enumerate(pk):
        left = 0 if not j else pk[j - 1] + v[pk[j - 1] : p + 1].argmin()
        right = len(v) - 1 if j + 1 == len(pk) else p + v[p : pk[j + 1] + 1].argmin()
        drop = max(noise + 3, v[p] - 15)
        a = b = int(p)
        while a > left and v[a] > drop:
            a -= 1
        while b < right and v[b] > drop:
            b += 1
        out.append((max(0, (a - 4) * 0.01), min(clip.duration, (b + 9) * 0.01)))
    return out


def merge(intervals, gap):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + gap + 1e-7:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def pool_matrix(spans, n):
    """Six variable-duration pools. The three inner bins together cover every point of the event."""
    out = np.zeros((len(spans), 6, n), "f")
    if not spans:
        return out
    starts, ends = np.array(spans, dtype="d").T / STEP
    if np.any(ends <= starts):
        raise ValueError("empty span")
    mid1 = (2 * starts + ends) / 3
    mid2 = (starts + 2 * ends) / 3
    a = np.stack([starts, starts, mid1, mid2, starts - 5, ends], axis=1)
    b = np.stack([ends, mid1, mid2, ends, starts, ends + 5], axis=1)
    t = np.arange(n)
    ov = np.maximum(0, np.minimum(b[:, :, None], t + 1) - np.maximum(a[:, :, None], t))
    return (ov / ov.sum(2, keepdims=True).clip(1.0e-8)).astype("f")


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.dropout = nn.Dropout(0.18)

    def forward(self, x, mask):
        z = self.conv((self.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
        return (x + self.dropout(nn.functional.gelu(z))) * mask


class SegmentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))
        self.emb = nn.Sequential(
            nn.Dropout(0.32), nn.Linear(EMB, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.tags = nn.Sequential(
            nn.Dropout(0.14), nn.Linear(DIM - EMB, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.blocks = nn.ModuleList(Block(96, d) for d in (1, 2, 4))
        self.norm = nn.LayerNorm(96)
        self.loc = nn.Linear(96, 1)
        self.classify = nn.Sequential(
            nn.Linear(96 * 6, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(96, 1),
        )

    def encode(self, x, mask):
        x = ((x - self.mu) / self.std).clamp(-6, 6)
        h = torch.cat([self.emb(x[:, :, :EMB]), self.tags(x[:, :, EMB:])], -1) * mask
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h) * mask
        return h, self.loc(h).squeeze(-1)

    def segments(self, h, pool):
        # pool: batch x proposals x six attention masks x full recording frames
        z = torch.bmm(pool.flatten(1, 2), h).view(pool.shape[0], pool.shape[1], -1)
        return self.classify(z).squeeze(-1)
