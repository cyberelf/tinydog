"""Matched four-layer speech embedding probes for dog presence and timing."""

import argparse
import json
import time

import numpy as np
from assets29 import MODELS, RES
from cache11 import CACHE
from cells25 import layout
from clean14 import usable
from encode29 import matrix as signal
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from linear12 import features
from sklearn.svm import LinearSVC


def matrix(p, c):
    _, _, lengths, start = layout(p)
    x = signal(p)[:, 768 * c["layer"] : 768 * (c["layer"] + 1)]
    if c["target"] == "dog":
        result = np.empty((len(start), 2304), "f")
        for i, (a, n) in enumerate(zip(start, lengths, strict=True)):
            data = x[a : a + n].astype("f")
            result[i] = np.r_[data.mean(0), data.max(0), data.std(0)]
    else:
        g, st = boundaries(p)
        result = np.empty((len(g), 1536), "f")
        left = 5 * (np.arange(len(g)) - st[g]) + start[g]
        last = start[g] + lengths[g] - 1
        for a in range(0, len(g), 256):
            sl = slice(a, a + 256)
            index = np.minimum(left[sl, None] + np.arange(10), last[sl, None])
            window = x[index].astype("f")
            result[sl] = np.column_stack([window.mean(1), window.max(1)])
    if not np.isfinite(result).all():
        raise ValueError("invalid acoustic feature")
    return result


def configs():
    out = {}
    for k, task, training in (
        ("v29", "dog", ["strong"]),
        ("b29", "broad", ["strong"]),
        ("s29", "dog", ["room"]),
        ("w29", "broad", ["room"]),
    ):
        for j in range(4):
            name = k + "_lang" + str(j)
            out[name] = {"key": name, "target": task, "parts": training, "layer": j}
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
        svc = LinearSVC(C=scale, dual=True, max_iter=4000, tol=5e-5, random_state=2903)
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
    save({"cfg": c, "metrics": metrics}, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        for c in configs().values():
            if ("strong" in c["parts"]) == (p == "valid"):
                train(c)
