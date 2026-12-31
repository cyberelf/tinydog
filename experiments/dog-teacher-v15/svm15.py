"""Audio-only linear probes for independent source and event evidence."""

import argparse
import json
import time

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from fit12 import boundaries, load
from halfgrid import counts, locations
from learner14 import labels
from learning import display, save, stats
from linear12 import features
from multiview15 import MODELS, RES
from sklearn.svm import LinearSVC


def embedding(part, k):
    files = index(part)["files"]
    h = counts(files)
    g, loc = locations(h)
    start = h.cumsum() - h
    if k == "perch":
        x = load(part, "perch15")
    else:
        from halfgrid import make

        if k not in ("atst", "passt"):
            raise ValueError(k)
        make(part, "repr")
        x = load(part, "half_repr")
        x = x[:, :768] if k == "atst" else x[:, 768:]
    if len(x) != len(g) or not np.isfinite(x).all():
        raise ValueError("missing embeddings")
    return x, h, start, g


def representation(part, k, local):
    x, h, st, g = embedding(part, k)
    avg = np.add.reduceat(x, st, axis=0) / h[:, None].astype("f")
    mx = np.maximum.reduceat(x, st, axis=0)
    if local:
        use = g[1:] == g[:-1]
        left = x[:-1][use]
        right = x[1:][use]
        z = np.column_stack([np.maximum(left, right), 0.5 * (left + right)])
        if len(z) != len(boundaries(part)[0]):
            raise ValueError(part)
        return z
    std = np.sqrt(
        np.maximum(
            0, np.add.reduceat(x * x, st, axis=0) / h[:, None].astype("f") - avg * avg
        )
    )
    return np.column_stack([mx, avg, std])


def partial(p, k, tag, weight):
    flag = tag == "broad"
    if p not in {"strong", "room", "animal", "extra", "background"}:
        raise ValueError("train only")
    mask = usable(p)
    if flag:
        mask = mask[boundaries(p)[0]]
    x = representation(p, k, flag)[mask]
    y = labels(p, tag)[mask]
    return x, y, np.full(len(y), weight)


def train(key, spec):
    name = RES / (key + ".json")
    if name.exists():
        if json.loads(name.read_text())["cfg"] != spec:
            raise ValueError("recipe changed")
        return
    tag = spec["tag"]
    raw = spec["source"]
    x, y, w = [
        np.concatenate(u)
        for u in zip(
            *[partial(p, raw, tag, weight) for p, weight in spec["parts"].items()],
            strict=True,
        )
    ]
    print(key, time.strftime("%T"), x.shape, int(y.sum()), flush=True)
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0)
    sd = np.maximum(sd, 0.04 * np.median(sd) + 1.0e-5)
    u = features(x, mu, sd).astype("d")
    del x
    margin = tag == "broad"
    beta = []
    for c in (1.0, 9.0):
        s = LinearSVC(
            C=c, dual=True, tol=0.00005, max_iter=3500, random_state=1531
        ).fit(u, y, sample_weight=w)
        beta.append(np.r_[s.intercept_[0], s.coef_[0]])
    coef = np.mean(beta, 0)
    fold = key + ".npz"
    np.savez(MODELS / fold, mu=mu, sd=sd, coef=coef)
    scores = {}
    d = dict(cfg=spec, head=fold, metrics=scores)
    for p in ["valid"] if "strong" in spec["parts"] else ["cal", "weak"]:
        z = apply(p, key, d)
        keep = usable(p)
        if margin:
            if p == "weak":
                continue
            keep = keep[boundaries(p)[0]]
        scores[p] = stats(z[keep], labels(p, tag)[keep])
        display(key + " " + p, scores[p])
    save(d, name)


def apply(p, key, spec=None):
    if spec is None:
        spec = json.loads((RES / (key + ".json")).read_text())
    cfg = spec["cfg"]
    x = representation(p, cfg["source"], cfg["tag"] == "broad")
    with np.load(MODELS / spec["head"]) as f:
        co = f["coef"]
        y = 3.0 * (features(x, f["mu"], f["sd"]) @ co[1:] + co[0])
    z = y.astype("f")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def specs():
    bank = {}
    for k in ("perch", "atst", "passt"):
        for prefix, ps, tag in (
            ("b15", {"strong": 1.0}, "broad"),
            ("v15", {"strong": 1.0}, "dog"),
            ("s15", {"room": 1.0}, "dog"),
            ("s15_plus", {"room": 1.0, "animal": 0.68, "extra": 0.46}, "dog"),
            ("s15_plus", {"room": 1.0, "animal": 0.68, "extra": 0.46}, "cat"),
            ("w15", {"room": 1.0}, "broad"),
        ):
            bank[prefix + "_sv_" + k + ("_cat" if tag == "cat" else "")] = dict(
                parts=ps, tag=tag, source=k
            )
    return bank


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("keys", nargs="+", choices=specs())
    for key in a.parse_args().keys:
        train(key, specs()[key])
