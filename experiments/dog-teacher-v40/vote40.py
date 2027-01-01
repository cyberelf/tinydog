"""Two train-only logistic classifiers on the held-out retrieval evidence."""

import argparse

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from fit12 import boundaries
from halfgrid import counts, locations
from learn13 import truth
from learning import save
from retrieve40 import MODELS, PARTS, RES, VIEWS
from sklearn.linear_model import LogisticRegression


def recipes():
    return {
        "profiles": VIEWS[:3],
        "audio": VIEWS[3:7],
        "bio": ["perch", "dog", "wav"],
        "dialogue": ["omni", "speech", "wav"],
        "clean": VIEWS[:-2],
        "everything": VIEWS,
        "contrast": VIEWS,
    }


def design(p, branch, views, contrast):
    h = counts(index(p)["files"])
    g, k = locations(h)
    st = h.cumsum() - h
    i = np.flatnonzero(k < h[g] - 1)
    if not np.array_equal(g[i], boundaries(p)[0]):
        raise ValueError("alignment")
    c = []
    for view in views:
        q = np.load(CACHE / p / (branch + "_" + view + "_lookup.npy"))
        if q.shape != (len(g), 18):
            raise ValueError("retrieval")
        c.append(q[:, 12:15] if contrast else q)
    v = np.column_stack(c)
    a, b = v[i], v[i + 1]
    win = np.column_stack([np.maximum(a, b), np.minimum(a, b), a, b])
    peak = np.maximum.reduceat(v, st)
    mean = np.add.reduceat(v, st, axis=0) / h[:, None]
    sd = np.sqrt(
        np.maximum(0, np.add.reduceat(v * v, st, axis=0) / h[:, None] - mean**2)
    )
    bottom = np.minimum.reduceat(v, st)
    clip = np.column_stack([peak, mean, sd, bottom])
    return win, clip


def learn(x, y, valid, file):
    z = x[valid]
    if not np.isfinite(z).all():
        raise ValueError("missing train scores")
    mu = z.mean(0, dtype="d")
    sd = z.std(0, dtype="d").clip(0.008)
    estimator = LogisticRegression(
        C=0.022 if file else 0.004, max_iter=750, tol=1e-6, solver="lbfgs"
    )
    estimator.fit(((z - mu) / sd).clip(-7, 7), y[valid])
    if estimator.n_iter_[0] >= 750:
        raise ValueError("convergence")
    return np.vstack(
        [mu, sd, estimator.coef_[0], np.full_like(mu, estimator.intercept_[0])]
    )


def predict(z, coef):
    mu, sd, w, b = coef
    return (((z - mu) / sd).clip(-7, 7) @ w + b[0]).astype("f")


def apply(p, branch, k):
    with np.load(MODELS / (branch + "_vote_" + k + ".npz")) as d:
        a, b = design(p, branch, recipes()[k], k == "contrast")
        z, q = predict(a, d["time"]), predict(b, d["clip"])
    if not np.isfinite(z).all() or not np.isfinite(q).all():
        raise ValueError("inference")
    name = branch + "_vote_" + k
    np.save(CACHE / p / (name + ".npy"), z)
    np.save(CACHE / p / ("file_" + name + ".npy"), q)


def train(branch):
    p = PARTS[branch]
    g, _st = boundaries(p)
    ok = usable(p)
    y = truth(p)
    # Presence uses the original whole-recording target, including audible tails.
    whole = truth(p, "dog")
    report = {}
    for k, views in recipes().items():
        m, n = design(p, branch, views, k == "contrast")
        x = learn(m, y, ok[g], False)
        z = learn(n, whole, ok, True)
        np.savez(MODELS / (branch + "_vote_" + k + ".npz"), time=x, clip=z)
        report[k] = {
            "views": views,
            "windows": int(ok[g].sum()),
            "files": int(ok.sum()),
            "dimension": int(m.shape[1]),
            "file_dimension": int(n.shape[1]),
        }
        for t in ["valid"] if p == "strong" else ["cal", "weak"]:
            apply(t, branch, k)
        print(branch, k, report[k], flush=True)
    save(report, RES / (branch + "_heads.json"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("branches", nargs="+", choices=PARTS)
    for t in a.parse_args().branches:
        train(t)
