"""Timed supervision, variable-length batches and a label-free inference path."""

import numpy as np
import torch
from clean14 import usable
from encode93 import layout93
from grid97 import TMP, TRAIN, subframes
from learn13 import refs
from project97 import BLOCKS, D

COLUMNS = ("broad", "pant", "bark", "cat", "speech")
Q = BLOCKS["text"]
PANELS = {
    "text": slice(0, Q),
    "output": slice(0, Q + BLOCKS["out"]),
    "all": slice(0, D),
    "latent": slice(Q, D),
    "depth": slice(Q + BLOCKS["out"], D),
}


def targets(p):
    if p not in TRAIN:
        raise ValueError("targets only available for training")
    n, f, _ = layout93(p)
    labels = refs(p)
    y = np.full((2 * f[-1], len(COLUMNS)), -1.0, "f")
    for i, (r, ns) in enumerate(zip(labels, n, strict=True)):
        a, b = 2 * f[i : i + 2]
        y[a:b, 0] = subframes(ns, r["broad"])
        if p != "strong":
            for j, k in enumerate(COLUMNS[1:], 1):
                y[a:b, j] = subframes(ns, r[k])
                if k in ("pant", "bark"):
                    mask = (y[a:b, 0] == 1) & (y[a:b, j] == 0)
                    y[a:b, j][mask] = -1.0
    return y


def n_windows(n, steps=25):
    return np.maximum(1, 1 + (n - 16000) // (steps * 320))


def batches(use, sizes, rng=None, max_frames=3900, max_batch=28):
    keys = sizes.astype("d")
    if rng is not None:
        keys = keys * rng.uniform(0.79, 1.21, len(keys))
    order = use[np.argsort(keys[use], kind="stable")]
    result = []
    j = 0
    while j < len(order):
        up = min(len(order), j + max_batch)
        while up - j > 1 and (up - j) * max(sizes[order[j:up]]) > max_frames:
            up -= 1
        result.append(order[j:up])
        j = up
    if rng is not None:
        rng.shuffle(result)
    if not np.array_equal(np.sort(np.concatenate(result)), np.sort(use)):
        raise ValueError("coverage")
    return result


class Samples:
    def __init__(self, p, kind, train=False, cache=TMP, panels=PANELS, width=D):
        self.part = p
        self.ns, self.ptr, _ = layout93(p)
        self.frames = np.diff(self.ptr)
        self.ticks = (self.ns + 319) // 320
        x = np.load(cache / f"{p}.npy", mmap_mode="r")
        if x.shape != (self.ptr[-1], width):
            raise ValueError("alignment")
        self.x = x[:, panels[kind]]
        self.use = np.arange(len(self.ns))
        self.y = None
        if train:
            self.y = targets(p)
            self.use = np.flatnonzero(usable(p))

    def batches(self, rng=None):
        return batches(self.use, self.frames, rng)

    def pack(self, ids, extra=0):
        size = max(25, int(max(self.frames[ids]))) + extra
        z = np.zeros((len(ids), size, self.x.shape[-1]), "f")
        y = np.full((len(ids), 2 * size, len(COLUMNS)), -1.0, "f")
        for j, i in enumerate(ids):
            a, b = self.ptr[i : i + 2]
            z[j, : b - a] = self.x[a:b]
            if self.y is not None:
                y[j, : 2 * (b - a)] = self.y[2 * a : 2 * b]
        return (
            torch.from_numpy(z),
            torch.from_numpy(self.ns[ids]),
            torch.from_numpy(y),
        )


def labels(ns, y):
    valid = torch.arange(y.shape[1], device=ns.device)[None] * 320 < ns[:, None]
    local = y[:, :, 0].clamp_min(0) * valid
    file = local.max(1).values
    # Use 100 ms steps during training. Every fifth output matches the evaluation grid.
    dense = local.unfold(1, 50, 5).amax(-1)
    active = (
        torch.arange(dense.shape[1], device=ns.device)[None] * 1600 + 16000
        <= ns[:, None]
    )
    active[:, 0] = True
    return valid, local, dense, active, file


def train_batches(samples, rng):
    groups = []
    for d in samples:
        groups.extend((d, ids) for ids in d.batches(rng))
    rng.shuffle(groups)
    return groups
