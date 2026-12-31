"""File and timing probes for Dog2vec. Fit normalization and projections on training data only."""

import argparse
import json
import time
import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from dog22 import MODELS, RES, tracks
from fit12 import boundaries
from halfgrid import counts, locations
from learn13 import truth
from learning import save, display, stats
from linear12 import features
from sklearn.svm import LinearSVC


def frames(p, layer):
    raw = tracks(p)
    if layer not in (0, 1, 2):
        raise ValueError("unknown layer")
    return raw[:, layer * 768 : (layer + 1) * 768]


def grid(p, layer):
    f = CACHE / p / ("half22_" + str(layer) + ".npy")
    files = index(p)["files"]
    g, pos = locations(counts(files))
    if not f.is_file():
        x = frames(p, layer)
        start, stop = np.asarray([r[2:] for r in files]).T
        z = []
        for i in range(0, len(g), 128):
            s = slice(i, i + 128)
            ix = start[g[s], None] + (25 * pos[s, None] + np.arange(25)) // 2
            ix = np.minimum(ix, stop[g[s], None] - 1)
            center = x[ix].astype("f")
            z.append(np.column_stack([center.mean(1), center.max(1)]).astype("f2"))
        np.save(f, np.vstack(z))
    return np.load(f, mmap_mode="r"), g


def matrix(p, c):
    x, g = grid(p, c["layer"])
    if c["target"] == "dog":
        st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        cnt = np.bincount(g)[:, None]
        a = x[:, :768].astype("f")
        mean = np.add.reduceat(a, st, axis=0) / cnt
        hi = np.maximum.reduceat(x[:, 768:], st, axis=0)
        dev = np.sqrt(
            np.maximum(0, np.add.reduceat(a * a, st, axis=0) / cnt - mean * mean)
        )
        v = np.column_stack([mean, hi, dev])
    else:
        ok = g[:-1] == g[1:]
        a, b = x[:-1][ok].astype("f"), x[1:][ok].astype("f")
        v = np.column_stack(
            [0.5 * (a[:, :768] + b[:, :768]), np.maximum(a[:, 768:], b[:, 768:])]
        )
        if len(v) != len(boundaries(p)[0]):
            raise ValueError("bad time grid")
    if not np.isfinite(v).all():
        raise ValueError("non-finite scores")
    return v.astype("f")


def configs():
    out = {}
    for k, task, training in (
        ("v22", "dog", ["strong"]),
        ("b22", "broad", ["strong"]),
        ("s22", "dog", ["room"]),
        ("w22", "broad", ["room"]),
    ):
        for j in range(3):
            name = k + "_dog" + str(j)
            out[name] = dict(key=name, target=task, parts=training, layer=j)
    return out


def apply(p, k, c=None):
    if c is None:
        c = json.loads((RES / (k + ".json")).read_text())["cfg"]
    with np.load(MODELS / (k + ".npz")) as q:
        x = features(matrix(p, c), q["mu"], q["dev"])
        z = 3.0 * (x @ q["weight"] + q["bias"])
    z = z.astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


def sample(p, c):
    if p not in ("room", "strong"):
        raise ValueError(p)
    ok = usable(p)
    if c["target"] == "broad":
        ok = ok[boundaries(p)[0]]
    return matrix(p, c)[ok], truth(p, c["target"])[ok]


def train(c):
    k = c["key"]
    path = RES / (k + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("changed experiment")
        return
    x, y = [
        np.concatenate(u) for u in zip(*[sample(p, c) for p in c["parts"]], strict=True)
    ]
    mu = x.mean(0, dtype="d").astype("f")
    std = x.std(0)
    dev = np.maximum(std, 0.05 * np.median(std) + 1e-5)
    a = features(x, mu, dev).astype("d")
    del x
    coef = []
    print(k, a.shape, int(y.sum()), time.strftime("%T"), flush=True)
    for scale in (1.0, 9.0):
        svc = LinearSVC(C=scale, dual=True, max_iter=4000, tol=5e-5, random_state=2203)
        svc.fit(a, y)
        coef.append(np.r_[svc.intercept_[0], svc.coef_[0]])
    b = np.mean(coef, axis=0)
    np.savez(MODELS / (k + ".npz"), mu=mu, dev=dev, bias=b[0], weight=b[1:])
    metrics = {}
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
        metrics[p] = stats(z[use], truth(p, t)[use])
        display(k + " " + p, metrics[p])
    save(dict(cfg=c, metrics=metrics), path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        for k, c in configs().items():
            if ("strong" in c["parts"]) == (p == "valid"):
                train(c)
