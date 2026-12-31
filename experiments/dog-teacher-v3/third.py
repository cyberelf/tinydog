"""Multi-label teacher. Speech and cat are independent auxiliary targets, never vetoes for dog."""

import mlx.core as mx
import numpy as np
from mlx import nn

from conv import aggregate
from data import ROOT, load
from prior import index_neighbours, names, normalize

FIT = ROOT / "fitted"
# input, substeps, seed, auxiliary weight, sampling variant, weight on real dog positives
RUNS = {
    "home": ("context", 2, 312, 0.22, "home", 1.0),
    "control": ("context", 3, 382, 0.0, "base", 1.0),
    "noise": ("context", 3, 382, 0.0, "mix", 1.0),
    "joint": ("context", 3, 382, 0.28, "mix", 1.0),
    "joint2": ("context", 1, 960, 0.20, "real", 1.5),
    "wideA": ("wide", 3, 248, 0.22, "real", 1.1),
    "wideB": ("wide", 1, 372, 0.12, "mix", 1.0),
    "solo": ("single", 3, 622, 0.27, "mix", 1.0),
    "solo2": ("single", 1, 127, 0.18, "real", 1.5),
}


def paths(k):
    if k in ("train", "valid", "test"):
        return names(k)
    if k == "bg":
        return np.repeat(np.arange(len(load(k, "pcm")) // 9), 9)
    return load(k, "paths")


def transform(a, field="beats"):
    with np.load(ROOT / "models" / (field + ".npz")) as norm:
        return normalize(a, norm["mean"], norm["scale"]).astype("float16")


def std(k, field="beats"):
    return transform(np.load(k + "_" + field + ".npy"), field)


class Multi(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.mode, steps = RUNS[key][:2]
        self.mask = nn.Dropout(0.4)
        self.proj = nn.Linear(3072, 160)
        self.norm = nn.LayerNorm(160)
        self.center = nn.Linear(160, 144)
        self.local = nn.Conv1d(160, 144, 3, padding=1)
        if self.mode in ("context", "wide"):
            self.align = nn.Linear(160, 144, bias=False)
            self.bilinear = nn.Linear(160, 144, bias=False)
        if self.mode == "wide":
            self.seq = nn.Conv1d(160, 128, 3, stride=2)
            self.local_gate = nn.Linear(128, 144)
            self.contrast = nn.Linear(160, 144, bias=False)
        self.post = nn.LayerNorm(144)
        self.out = nn.Linear(144, steps * 3)
        self.drop = nn.Dropout(0.28)

    def __call__(self, x):
        h = nn.silu(self.norm(self.proj(self.mask(x.astype(mx.float32)))))
        if self.mode == "wide":
            memory = h[:, 18:]
            h = h[:, :18].reshape(h.shape[0], 3, 6, 160)
        if self.mode in ("context", "wide"):
            c = h[:, 1]
            r = mx.concatenate([h[:, 0, 3:], h[:, 2, :3]], axis=1)
            aligned = self.align(r) + self.bilinear(self.drop(c * r))
        else:
            c = h
            aligned = 0
        a = self.center(c) + self.local(self.drop(c)) + aligned
        if self.mode == "wide":
            region = nn.silu(self.seq(self.drop(memory)))
            prior = self.local_gate(self.drop(region.mean(1) + 0.4 * region.max(1)))
            a = a + (prior + self.contrast(memory[:, 4] - memory.mean(1)))[:, None, :]
        if self.mode == "long":
            a = a[:, 3:9]
        z = self.out(self.drop(nn.silu(self.post(a))))
        return z.reshape(z.shape[0], -1, 3).transpose(0, 2, 1)


def model(key):
    net = Multi(key)
    net.load_weights(str(FIT / (key + ".safetensors")))
    net.eval()
    return net


def padded(x):
    return np.concatenate([x, np.zeros_like(x[:1])])


def neighbourhood(grid):
    # +/- 4 hops from the current window, stopped at each recording boundary.
    ix = grid[:, 1]
    all_ids = [ix]
    for j in range(4):
        l = all_ids[0]
        r = all_ids[-1]
        all_ids = (
            [np.where(l < 0, -1, grid[l, 0])]
            + all_ids
            + [np.where(r < 0, -1, grid[r, 2])]
        )
    return np.stack(all_ids, 1)


def pooled(x):
    return np.concatenate(
        [
            x[i : i + 512].mean(1, dtype=np.float32).astype("float16")
            for i in range(0, len(x), 512)
        ]
    )


def wide_input(x, pool, ix):
    loc = x[ix[:, 3:6]].reshape(len(ix), 18, -1)
    return np.concatenate([loc, pool[ix]], axis=1)


def run(net, x, idx):
    net.eval()
    results = []
    if net.mode == "wide":
        idx = neighbourhood(idx)
        pool = pooled(x)
    for i in range(0, len(idx), 160):
        part = idx[i : i + 160]
        a = wide_input(x, pool, part) if net.mode == "wide" else x[part]
        z = net(mx.array(a))
        results.append(np.asarray(aggregate(z)))
    out = np.concatenate(results)
    assert np.isfinite(out).all()
    return out


def outputs(keys, features, p):
    result = {}
    for field in ["beats", "long"]:
        select = [
            k for k in keys if field == ("long" if RUNS[k][0] == "long" else "beats")
        ]
        if select:
            data = padded(transform(features[field], field))
            for key in select:
                ix = (
                    index_neighbours(p)
                    if RUNS[key][0] in ("context", "wide")
                    else np.arange(len(p))
                )
                result[key] = run(model(key), data, ix)[:, 0]
    return result
