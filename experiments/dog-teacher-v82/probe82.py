"""Four linear readouts per view, trained only on the same short training files."""

import argparse
import time

import numpy as np
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import save
from linear12 import features
from pad82 import MODELS, RES, VARIANTS, read, short
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import LinearSVC


def rows(p):
    ix, n, ln, st = short(p)
    g, wst = boundaries(p)
    use = np.isin(g, ix)
    i = np.searchsorted(ix, g[use])
    if not np.array_equal(g[use], ix[i]):
        raise ValueError("recordings")
    offset = np.arange(len(g))[use] - wst[g[use]]
    return ix, ln[ix], use, i, offset


def repr82(h, x):
    ix, ln, use, i, offset = h
    start = ln.cumsum() - ln
    if len(x) != ln.sum():
        raise ValueError("length")
    a = x.astype("f")
    sm = np.add.reduceat(a, start, axis=0)
    mx = np.maximum.reduceat(a, start, axis=0)
    mu = sm / ln[:, None]
    sd = (np.add.reduceat(a * a, start, axis=0) / ln[:, None] - mu**2).clip(0) ** 0.5
    f = np.column_stack([mu, mx, sd]).astype("f")
    w = np.empty((len(i), 2 * a.shape[1]), dtype="f")
    for j in range(0, len(i), 256):
        u = slice(j, j + 256)
        z = i[u]
        pos = np.minimum(offset[u, None] * 5 + np.arange(10), ln[z, None] - 1)
        b = a[start[z, None] + pos]
        w[u] = np.column_stack([b.mean(1), b.max(1)])
    if not np.isfinite(f).all() or not np.isfinite(w).all():
        raise ValueError("invalid")
    return {"scene": f, "window": w}


def train(x, y):
    mu = x.mean(0, dtype="d").astype("f")
    std = x.std(0)
    dev = np.maximum(std, 0.05 * np.median(std) + 1.0e-5)
    a = features(x, mu, dev).astype("d")
    coef = []
    for c in (1.0, 9.0):
        m = LinearSVC(C=c, dual=True, max_iter=4000, tol=5.0e-5, random_state=8203)
        m.fit(a, y)
        coef.append(np.r_[m.intercept_[0], m.coef_[0]])
    v = np.mean(coef, 0)
    return dict(mu=mu, dev=dev, weight=v[1:], bias=v[0])


def values(x, c):
    return 3 * (features(x, c["mu"], c["dev"]) @ c["weight"] + c["bias"])


def label(p, k):
    if p not in ("strong", "valid"):
        raise ValueError("labels")
    ix, ln, use, i, offset = rows(p)
    loc = k == "window"
    av = usable(p)[ix]
    return (truth(p)[use], av[i]) if loc else (truth(p, "dog")[ix], av)


def process(p, mode, fit=False):
    if fit and p != "strong":
        raise ValueError("train only")
    data = read(p, mode)
    h = rows(p)
    result = {"scene": [], "window": []}
    for j in range(4):
        views = repr82(h, data[:, 768 * j : 768 * (j + 1)])
        for key, x in views.items():
            source = MODELS / f"{mode}_{key}_{j}.npz"
            if fit:
                y, ok = label(p, key)
                c = train(x[ok], y[ok])
                np.savez(source, **c)
            with np.load(source) as pack:
                z = values(x, pack)
            if fit:
                np.testing.assert_allclose(z, values(x, c), rtol=0, atol=1.0e-12)
            result[key].append(z)
    return {k: np.column_stack(v) for k, v in result.items()}


def fit_one(mode):
    process("strong", mode, True)
    pred = process("valid", mode)
    out = {}
    for k, x in pred.items():
        y, ok = label("valid", k)
        assert ok.all()
        t, m = label("strong", k)
        measure = lambda z: dict(
            auc=float(roc_auc_score(y, z)), ap=float(average_precision_score(y, z))
        )
        out[k] = dict(
            train=int(m.sum()),
            train_positive=int(t[m].sum()),
            total=len(y),
            positive=int(y.sum()),
            mean=measure(x.mean(1)),
            taps=[measure(v) for v in x.T],
        )
        print(mode, k, len(y), out[k]["mean"], time.strftime("%T"), flush=True)
    save(out, RES / f"{mode}_probe82.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="+", choices=["control", *VARIANTS])
    for m in ap.parse_args().modes:
        fit_one(m)
