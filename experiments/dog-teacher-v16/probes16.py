"""Test generic 2-second acoustic features with separate scene and window supervision."""

import argparse
import json
import time

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from fit12 import boundaries
from halfgrid import counts, locations
from learn13 import truth
from learning import save, display, stats
from linear12 import features
from sklearn.svm import LinearSVC
from assets16 import RES, MODELS

TAPS = ("a12", "a23", "a32")


def representation(p, tap, whole):
    k = TAPS.index(tap)
    x = np.load(CACHE / p / "hidden16.npy", mmap_mode="r")[:, k].astype("f")
    h = counts(index(p)["files"])
    g, _ = locations(h)
    if len(x) != len(g) or not np.isfinite(x).all():
        raise ValueError("incomplete features")
    if whole:
        first = h.cumsum() - h
        mean = np.add.reduceat(x, first, axis=0) / h[:, None].astype("f")
        high = np.maximum.reduceat(x, first, axis=0)
        dev = (
            np.maximum(
                0,
                np.add.reduceat(x * x, first, axis=0) / h[:, None].astype("f")
                - mean * mean,
            )
            ** 0.5
        )
        return np.column_stack([mean, high, dev])
    mask = g[1:] == g[:-1]
    left = x[:-1][mask]
    right = x[1:][mask]
    z = np.column_stack([(left + right) * 0.5, np.maximum(left, right)])
    if len(z) != len(boundaries(p)[0]):
        raise ValueError("wrong window count")
    return z


def configs():
    opts = {}
    for k in TAPS:
        for key, parts, y in (
            ("v16", {"strong": 1.0}, "dog"),
            ("b16", {"strong": 1.0}, "broad"),
            ("s16", {"room": 1.0}, "dog"),
            ("w16", {"room": 1.0}, "broad"),
            ("s16_plus", {"room": 1.0, "animal": 0.66, "extra": 0.40}, "dog"),
            ("s16_other", {"room": 1.0, "animal": 0.66, "extra": 0.40}, "cat"),
        ):
            name = key + "_" + k
            opts[name] = dict(name=name, tap=k, parts=parts, target=y)
    return opts


def apply(p, k, c=None):
    if c is None:
        c = json.loads((RES / (k + ".json")).read_text())["cfg"]
    with np.load(MODELS / (k + ".npz")) as f:
        data = representation(p, c["tap"], c["target"] != "broad")
        co = f["coef"]
        z = 3.0 * (features(data, f["mu"], f["std"]) @ co[1:] + co[0])
    z = z.astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


def prepare(c, p, w):
    if p not in ("room", "animal", "extra", "strong"):
        raise ValueError(p)
    t = c["target"]
    good = usable(p)
    if t == "broad":
        good = good[boundaries(p)[0]]
    x = representation(p, c["tap"], t != "broad")
    return x[good], truth(p, t)[good], np.full(int(good.sum()), w)


def train(c):
    k = c["name"]
    path = RES / (k + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("changed recipes")
        return
    x, y, w = [
        np.concatenate(u)
        for u in zip(*[prepare(c, p, w) for p, w in c["parts"].items()], strict=True)
    ]
    print(k, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    mu = x.mean(0, dtype="d").astype("f")
    dev = x.std(0)
    dev = np.maximum(dev, 0.04 * np.median(dev) + 1e-5)
    a = features(x, mu, dev).astype("d")
    del x
    co = []
    for scale in (1.0, 9.0):
        svc = LinearSVC(C=scale, dual=True, max_iter=4000, tol=5e-5, random_state=1605)
        svc.fit(a, y, sample_weight=w)
        co.append(np.r_[svc.intercept_[0], svc.coef_[0]])
    np.savez(MODELS / (k + ".npz"), coef=np.mean(co, 0), mu=mu, std=dev)
    met = {}
    for p in ["valid"] if "strong" in c["parts"] else ["cal", "weak"]:
        z = apply(p, k, c)
        t = c["target"]
        use = usable(p)
        if t == "broad":
            g, st = boundaries(p)
            if p == "weak":
                z = np.maximum.reduceat(z, st)
                t = "dog"
            else:
                use = use[g]
        met[p] = stats(z[use], truth(p, t)[use])
        display(k + " " + p, met[p])
    save(dict(cfg=c, metrics=met), path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    a = ap.parse_args()
    for k in a.keys:
        train(configs()[k])
