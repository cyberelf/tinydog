"""Record-level retrieval for species identity, with an independent bank of references."""

import argparse

import numpy as np
from cache11 import CACHE
from clean14 import usable
from clock32 import mapping
from contrast54 import reduce
from contrast58 import average
from encode54 import read as other
from encode58 import read
from fit12 import boundaries
from learn13 import truth
from learning import save
from pool62 import MODELS, PART, RES
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

VIEWS = ("global", "patch", "raw", "clap", "phrases")
KEYS = (*VIEWS, "equal", "reliable")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-7)


def summarize(p):
    a, b = read(p), other(p)
    mask = mapping(p).owner[:, ::2]
    g, st = boundaries(p)
    # Select prominent animal-like moments using frozen queries. The same
    # scoring rule applies to all files without looking at species labels.
    m = average(a["cell"], mask)
    q = m.reshape(len(g), 2, -1).mean(1)
    animal = q[:, [0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 15, 17, 20, 21, 33, 35]].max(1)
    animal -= q[:, [7, 22, 23, 24, 25, 27, 36, 39, 40, 41]].max(1) * 0.55
    top = np.maximum.reduceat(animal, st)[g]
    w = np.exp((animal - top).clip(-15.0, 0.0))
    weight = w / np.add.reduceat(w, st)[g]

    def fixed(k):
        return np.add.reduceat(k * weight[:, None], st)

    glob = a["global_audio"].astype("f")[np.nonzero(mask)[0]]
    result = {
        "global": fixed(glob),
        "phrases": fixed(q),
        "patch": fixed(average(a["local"], mask)),
        "raw": fixed(average(a["raw"], mask)),
        "clap": fixed(reduce(b["late"], mask)),
    }
    if not all(len(v) == len(st) and np.isfinite(v).all() for v in result.values()):
        raise ValueError("alignment")
    return result


def kernel(x, y):
    gram = (x @ y.T).clip(-1.0, 1.0)
    return 0.7 * gram + 0.6 * gram**2 + 0.45 * np.exp(3.0 * (gram - 1.0))


def learn(k, x, y):
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1.0e-4) ** 0.55
    p = unit((x - mu) / sd).astype("d")
    a = kernel(p, p)
    tasks = []
    for reg in (0.08, 0.35, 1.25):
        t = np.linalg.solve(a + np.eye(len(y)) * reg, np.eye(len(y)))
        coef = t @ (2.0 * y - 1.0)
        # Leave-one-out predictions conditional on the unlabeled scaler.
        loo = 2.0 * y - 1.0 - coef / np.diag(t)
        tasks.append((coef, loo))
    beta, v = [np.mean(u, axis=0) for u in zip(*tasks, strict=True)]
    scale = 2.0 / max(0.25, np.std(v))
    np.savez(MODELS / (k + ".npz"), mu=mu, sd=sd, bank=p, beta=beta, scale=scale)
    return {"auc": float(roc_auc_score(y, v)), "correct": int(((v >= 0) == y).sum())}


def apply(p):
    x = summarize(p)
    z = {}
    trust = []
    for k in VIEWS:
        with np.load(MODELS / (k + ".npz")) as d:
            u = unit((x[k] - d["mu"]) / d["sd"]).astype("d")
            a = d["bank"]
            z[k] = np.clip(d["scale"] * (kernel(u, a) @ d["beta"]), -6.0, 6.0)
            trust.append((u @ a.T).max(1))
    v = np.stack([z[k] for k in VIEWS])
    z["equal"] = v.mean(0)
    r = np.stack(trust)
    z["reliable"] = (softmax(r * 7.0, axis=0) * v).sum(0) * np.clip(
        2.0 * r.max(0), 0.0, 1.0
    )
    for k, f in z.items():
        if not np.isfinite(f).all():
            raise ValueError("score")
        np.save(CACHE / p / ("species62_" + k + ".npy"), f.astype("f"))
    return z


def train():
    ok = np.load(CACHE / PART / "ok62.npy")
    y = np.load(CACHE / PART / "y62.npy")[ok]
    x = summarize(PART)
    stats = {k: learn(k, x[k][ok], y) for k in VIEWS}
    print("bank", len(y), stats, flush=True)
    save({"samples": len(y), "leave_one_out": stats}, RES / "bank62.json")


def dev(p):
    if p not in ("valid", "cal", "weak"):
        raise ValueError("dev only")
    z = apply(p)
    ok = usable(p)
    dog = truth(p, "dog")
    out = {}
    groups = {"dog": ok & dog, "other": ok & ~dog}
    if p != "valid":
        cat = truth(p, "cat")
        groups["cat"] = ok & cat & ~dog
        groups["mixed"] = ok & cat & dog
    for k, v in z.items():
        r = {
            g: {"n": int(m.sum()), "positive": int((v[m] >= 0).sum())}
            for g, m in groups.items()
        }
        if "cat" in groups and groups["cat"].any():
            use = groups["cat"] | groups["dog"]
            r["dog_vs_cat_auc"] = float(roc_auc_score(dog[use], v[use]))
        out[k] = r
    print(p, out["equal"], flush=True)
    save(out, RES / (p + "_diagnostic62.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=("bank", "valid", "weak", "cal"))
    for s in ap.parse_args().steps:
        if s == "bank":
            train()
        else:
            dev(s)
