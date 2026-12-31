"""Learn P(number of positive 1 s windows >= k) from audio features, for all k.
All rank transformations run within one recording, with no labels at prediction time.
"""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries, load
from frontier35 import RES, ROOT
from learn13 import truth
from learning import save
from scipy.optimize import isotonic_regression
from scipy.special import expit, logit

MODELS = ROOT / "models"
PARTS = {"b35": ["strong"], "w35": ["room", "animal", "extra"]}
KINDS = ["direct", "quantile", "acoustic", "joint", "positive"]
TRAIN = frozenset(k for parts in PARTS.values() for k in parts)


def offsets(st, n):
    return zip(st, np.r_[st[1:], n], strict=True)


def make(p):
    g, st = boundaries(p)
    raw = np.column_stack(
        [load(p, k) for k in ["basic", "compact", "additional"]]
    ).astype("f")
    if not np.isfinite(raw).all() or len(g) != len(raw):
        raise ValueError("input")
    a, b = [load(p, k)[:, :8].astype("f").max(1) for k in ["atst", "passt"]]
    y = logit(load(p, "yam")[:, 69:76].astype("f").max(1).clip(0.0001, 0.9999))
    proxy = 0.4 * (a + b) + 0.2 * y
    sorted_cols = np.empty_like(raw)
    j = np.arange(len(g)) - st[g]
    n = np.bincount(g)[g]
    ranks = np.empty(len(g), int)
    ix = np.empty(len(g), int)
    for lo, hi in offsets(st, len(g)):
        sorted_cols[lo:hi] = np.sort(raw[lo:hi], axis=0)[::-1]
        order = np.argsort(-proxy[lo:hi], kind="stable")
        ix[lo:hi] = lo + order
        ranks[lo + order] = np.arange(hi - lo)
    q = proxy[ix]
    prev = q[np.arange(len(g)) - (j > 0)]
    after = q[np.arange(len(g)) + (j + 1 < n)]
    bounds = np.maximum.reduceat(q, st)[g], np.minimum.reduceat(q, st)[g]
    position = np.column_stack(
        [
            j + 1,
            n,
            n - j,
            (j + 0.5) / n,
            j / n,
            (n - j - 1) / n,
            q,
            prev - q,
            q - after,
            bounds[0] - q,
            q - bounds[1],
        ]
    ).astype("f")
    if not np.array_equal(g[ix], g) or not np.array_equal(
        ix[st[g] + ranks], np.arange(len(g))
    ):
        raise ValueError("invalid ordering")
    return g, st, raw, sorted_cols, position, ix


def matrix(d, kind):
    _g, _st, x, quant, order, uid = d
    if kind == "direct":
        return x
    if kind == "quantile":
        return np.column_stack([order, quant])
    if kind == "acoustic":
        return np.column_stack([order, x[uid]])
    if kind in ("joint", "positive"):
        return np.column_stack([order, x[uid], quant[:, ::3]])
    raise ValueError(kind)


def training(p, d, kind):
    if p not in TRAIN:
        raise ValueError("training only")
    g, st = d[:2]
    keep = usable(p)[g]
    y = truth(p)
    n = np.add.reduceat(y, st)
    if kind != "direct":
        j = np.arange(len(g)) - st[g]
        y = j < n[g]
        if not np.array_equal(np.add.reduceat(y, st), n):
            raise ValueError("count target")
    w = np.ones(len(y), "f")
    if p == "animal":
        w *= 0.63
    elif p == "extra":
        w *= np.where(n[g] > 0, 0.8, 0.24)
    if kind == "positive":
        w *= np.where(n[g] > 0, 1.0, 0.03)
    x = matrix(d, kind)
    return x[keep], y[keep], w[keep]


def increasing_probability(g, st, values):
    # Pool adjacent violations of P(N >= k+1) <= P(N >= k).
    u = expit(values.astype("d"))
    z = u.copy()
    for lo, hi in offsets(st, len(g)):
        z[lo:hi] = isotonic_regression(u[lo:hi], increasing=False).x
    if not np.allclose(np.add.reduceat(u, st), np.add.reduceat(z, st)):
        raise ValueError("projection changed expected counts")
    if (np.diff(z)[g[1:] == g[:-1]] > 1.0e-10).any():
        raise ValueError("not monotone")
    return logit(z.clip(1.0e-6, 1.0 - 1.0e-6)).astype("f")


def apply(p, name, data=None, c=None):
    if c is None:
        c = json.loads((RES / (name + ".json")).read_text())["cfg"]
    if data is None:
        data = make(p)
    x = matrix(data, c["kind"])
    values = []
    for seed in c["seeds"]:
        model = lgb.Booster(model_file=str(MODELS / (name + "_" + str(seed) + ".txt")))
        values.append(model.predict(x, raw_score=True, num_threads=2))
    score = np.mean(values, 0).astype("f")
    if c["kind"] != "direct":
        score = increasing_probability(data[0], data[1], score)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite prediction")
    # Ordinal values are NOT ordinary time scores. Keep them in a separate namespace.
    path = (
        CACHE
        / p
        / (name + ".npy" if c["kind"] == "direct" else "ordinal_" + name + ".npy")
    )
    np.save(path, score)
    return score


def fit(c, train, dev):
    name = c["name"]
    path = RES / (name + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("different setting")
        return
    k = c["kind"]
    arrays = [training(p, v, k) for p, v in train.items()]
    x, y, w = [np.concatenate(t) for t in zip(*arrays, strict=True)]
    del arrays
    print(name, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    for seed in c["seeds"]:
        net = lgb.LGBMClassifier(
            num_leaves=23,
            max_depth=7,
            learning_rate=0.055,
            n_estimators=190,
            random_state=seed,
            min_child_samples=34,
            reg_lambda=2.0,
            colsample_bytree=0.23,
            subsample=0.84,
            subsample_freq=1,
            max_bin=63,
            n_jobs=2,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        net.fit(x, y, sample_weight=w)
        net.booster_.save_model(str(MODELS / (name + "_" + str(seed) + ".txt")))
        del net
    del x
    diag = {}
    for p, d in dev.items():
        z = apply(p, name, d, c)
        if p == "weak":
            continue
        y = truth(p)
        _g, st = d[:2]
        k0 = usable(p)
        actual = np.add.reduceat(y, st)[k0]
        expected = np.add.reduceat(expit(z.astype("d")), st)[k0]
        hard = np.add.reduceat(z >= 0, st)[k0]
        diag = {
            "mean_absolute_error": float(abs(expected - actual).mean()),
            "positive_mae": float(abs(expected - actual)[actual > 0].mean()),
            "positive_exact_count": int(((actual == hard) & (actual > 0)).sum()),
            "positive_files": int((actual > 0).sum()),
            "empty_alerts": int((hard[actual == 0] > 0).sum()),
        }
        print(name, p, diag, time.strftime("%T"), flush=True)
    save({"cfg": c, "diagnostic": diag}, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=PARTS)
    parser.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    a = parser.parse_args()
    train = {p: make(p) for p in PARTS[a.branch]}
    dev = {p: make(p) for p in (["valid"] if a.branch == "b35" else ["cal", "weak"])}
    for k in a.kinds:
        fit(
            {
                "name": a.branch + "_" + k,
                "parts": list(train),
                "seeds": [3511, 3517, 3527],
                "kind": k,
            },
            train,
            dev,
        )
