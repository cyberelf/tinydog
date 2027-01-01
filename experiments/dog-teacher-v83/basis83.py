"""Training-only acoustic projections. Align each extractor to the original 100 ms grid."""

import argparse
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE
from cells25 import features, layout
from clean14 import usable
from encode29 import matrix
from learning import save
from speech14 import tracks

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
DIMS = {"base": 128, "speech": 256, "wav": 160, "omni": 192, "environment": 160}


def decimate(p, x):
    files, n, l, st = layout(p)
    y = np.empty((l.sum(), x.shape[1]), "f2")
    for i, (_, ns, a, b) in enumerate(files):
        t = np.minimum(np.arange(l[i] * 5) // 2, b - a - 1) + a
        y[st[i] : st[i] + l[i]] = x[t].astype("f").reshape(l[i], 5, -1).mean(1)
    return y


def views(p):
    files, n, l, st = layout(p)
    h = np.maximum(2, n // 8000)

    def table(k):
        return np.load(CACHE / p / (k + ".npy"), mmap_mode="r")

    yield "base", features(p), l, 128
    s = matrix(p)
    for i in range(4):
        yield "speech" + str(i), s[:, 768 * i : 768 * (i + 1)], l, 64
    v = tracks(p)
    for i in range(2):
        yield "wav" + str(i), decimate(p, v[:, 768 * i : 768 * (i + 1)]), l, 80
    z = table("hidden16")
    for i in range(3):
        yield "omni" + str(i), z[:, i], h, 64
    v = table("half_repr")
    for i in range(2):
        yield "environment" + str(i), v[:, 768 * i : 768 * (i + 1)], h, 80


def fit(x, k):
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").astype("f")
    sd = sd.clip(np.median(sd) * 0.04 + 1e-6)
    a = ((x.astype("f") - mu) / sd).clip(-6, 6)
    v, u = np.linalg.eigh((a.T @ a) / len(a))
    var = v[::-1][:k].clip(1.0e-5)
    # Partial whitening downweights extremely low-variance coordinates.
    basis = u[:, ::-1][:, :k] / (var + 0.2) ** 0.375
    return dict(mu=mu, sd=sd, basis=basis.astype("f")), float(var.sum() / v.sum())


def build(p, train=False):
    if train and p != "strong":
        raise ValueError("training only")
    files, n, l, st = layout(p)
    w = CACHE / p / "basis83.npy"
    new = w.with_suffix(".part.npy")
    data = np.lib.format.open_memmap(
        new, mode="w+", shape=(l.sum(), sum(DIMS.values())), dtype="f2"
    )
    j = 0
    report = {}
    for name, x, lengths, width in views(p):
        if len(x) != lengths.sum():
            raise ValueError("shape")
        out = MODELS / (name + ".npz")
        if train:
            ok = np.repeat(usable(p), lengths)
            use = np.flatnonzero(ok)
            if len(use) > 20000:
                use = np.sort(
                    np.random.default_rng(8301).choice(use, 20000, replace=False)
                )
            params, ratio = fit(x[use], width)
            np.savez(out, **params)
            report[name] = dict(
                used=len(use), input=x.shape[1], output=width, variance=ratio
            )
        with np.load(out) as z:
            a = np.empty((len(x), width), "f")
            for q in range(0, len(x), 2048):
                s = slice(q, q + 2048)
                a[s] = ((x[s].astype("f") - z["mu"]) / z["sd"]).clip(-6, 6) @ z["basis"]
        if name.startswith(("omni", "environment")):
            g = np.repeat(np.arange(len(l)), l)
            t = (np.arange(len(g)) - st[g]) // 5
            ix = (lengths.cumsum() - lengths)[g] + np.minimum(t, lengths[g] - 1)
            a = a[ix]
        if len(a) != len(data) or not np.isfinite(a).all():
            raise ValueError("matrix")
        data[:, j : j + width] = a.clip(-8, 8)
        j += width
        print(p, name, a.shape, time.strftime("%T"), flush=True)
    if j != data.shape[1]:
        raise ValueError("width")
    data.flush()
    del data
    new.replace(w)
    if train:
        save(report, RES / "basis83.json")


def read(p):
    x = np.load(CACHE / p / "basis83.npy", mmap_mode="r")
    if x.shape != (layout(p)[2].sum(), sum(DIMS.values())):
        raise ValueError("cache")
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["strong", "valid"])
    for p in ap.parse_args().parts:
        build(p, p == "strong")
