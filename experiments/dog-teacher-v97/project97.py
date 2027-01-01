"""Fit all scales and subspaces on training audio alone. Preserve 25 Hz time resolution."""

import argparse
import time

import numpy as np
from clean14 import usable
from encode93 import layout93, read93
from grid97 import DEV, MODELS, RES, TMP, TRAIN
from learning import save
from prompts93 import PROMPTS

BLOCKS = {
    "text": len(PROMPTS),
    "out": 160,
    "layer7": 80,
    "layer14": 80,
    "layer21": 80,
    "layer28": 80,
}
D = sum(BLOCKS.values())


def views(p):
    n, f, h = layout93(p)
    yield "text", read93(p, "logit"), f
    yield "out", read93(p, "out"), f
    taps = read93(p, "tap")
    for i, key in enumerate(list(BLOCKS)[2:]):
        yield key, taps[:, i], h


def learn(x, k):
    x = np.asarray(x, dtype="f")
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").astype("f")
    sd = np.maximum(sd, np.median(sd) * 0.05 + 1.0e-6)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite")
    z = ((x - mu) / sd).clip(-7, 7)
    if k == x.shape[1]:
        return dict(mu=mu, sd=sd), 1.0
    eig, v = np.linalg.eigh((z.T @ z) / len(z))
    var = eig[::-1][:k].clip(0.0001)
    basis = v[:, ::-1][:, :k]
    # Fix column signs for reproducible projections across implementations.
    basis = basis * np.sign(basis[np.argmax(abs(basis), 0), np.arange(k)])
    coef = (basis / np.sqrt(var + 0.1)).astype("f")
    return dict(mu=mu, sd=sd, coef=coef), float(var.sum() / eig.sum())


def fit():
    p = "strong"
    keep = usable(p, strict=True)
    rng = np.random.default_rng(9701)
    rows = {}
    MODELS.mkdir(exist_ok=True)
    for name, x, ptr in views(p):
        ids = np.concatenate(
            [
                rng.choice(np.arange(a, b), min(10, b - a), replace=False)
                for a, b, ok in zip(ptr[:-1], ptr[1:], keep, strict=True)
                if ok
            ]
        )
        params, r = learn(x[np.sort(ids)], BLOCKS[name])
        rows[name] = dict(
            frames=len(ids), retained=r, input_dim=x.shape[-1], components=BLOCKS[name]
        )
        np.savez(MODELS / (name + ".npz"), **params)
        print("projection", name, rows[name], time.strftime("%T"), flush=True)
    save(rows, RES / "subspaces97.json")


def project(x, params):
    z = ((np.asarray(x, dtype="f") - params["mu"]) / params["sd"]).clip(-7, 7)
    if "coef" in params:
        z = (z @ params["coef"]).clip(-7, 7)
    if not np.isfinite(z).all():
        raise ValueError("projection")
    return z


def locations(f, h):
    # Interpolate the 100 ms states at the center of each 40 ms acoustic frame.
    group = np.repeat(np.arange(len(f) - 1), np.diff(f))
    t = ((np.arange(f[-1]) - f[group]) + 0.5) * 0.4 - 0.5
    t = t.clip(0, h[group + 1] - h[group] - 1)
    left = t.astype(int) + h[group]
    right = np.minimum(left + 1, h[group + 1] - 1)
    if (left < h[group]).any() or (right >= h[group + 1]).any():
        raise ValueError("cross-recording interpolation")
    return left, right, (t - np.floor(t)).astype("f")[:, None]


def pack(p):
    TMP.mkdir(exist_ok=True)
    n, f, h = layout93(p)
    a, b, w = locations(f, h)
    path = TMP / (p + ".npy")
    tmp = TMP / (p + ".part.npy")
    out = np.lib.format.open_memmap(tmp, dtype="f2", shape=(int(f[-1]), D), mode="w+")
    left = 0
    for name, x, ptr in views(p):
        with np.load(MODELS / (name + ".npz")) as u:
            params = dict(u)
        width = BLOCKS[name]
        data = np.empty((len(x), width), "f")
        for i in range(0, len(x), 4096):
            data[i : i + 4096] = project(x[i : i + 4096], params)
        if name.startswith("layer"):
            if not np.array_equal(ptr, h):
                raise ValueError("basis")
            data = data[a] + (data[b] - data[a]) * w
        elif not np.array_equal(ptr, f):
            raise ValueError("basis")
        out[:, left : left + width] = data
        left += width
        del data
    if left != D:
        raise ValueError("feature count")
    out.flush()
    del out
    tmp.replace(path)
    print("features", p, len(n), f[-1], D, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=TRAIN + DEV)
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    if args.fit:
        fit()
    for p in args.parts:
        pack(p)
