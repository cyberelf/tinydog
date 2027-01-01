"""Learn four half-second occupancy patterns from source-disjoint training predictions."""

import argparse
import time

import lightgbm as lgb
import numpy as np
from base55 import dev
from cache11 import CACHE
from chain57 import decode
from clean14 import usable
from coarse21 import layout
from edge57 import MODELS, RES, features
from fit12 import boundaries
from grid55 import edges, read
from halfgrid import half_truth
from learn13 import truth
from learning import display, save, stats
from source55 import FAMILIES

STYLES = ("scores", "edge", "inside", "binary")
CASES = [
    s + "_" + k for s in STYLES[:-1] for k in ("local", "joint", "naive", "sequence")
] + ["binary"]
SEEDS = (5701, 5711, 5717)


def labels(p, keep):
    h = half_truth(p)
    cells = layout(p, 1)[0]
    same = cells[1:] == cells[:-1]
    y = (2 * h[:-1] + h[1:])[same]
    if not np.array_equal(y > 0, truth(p)):
        raise ValueError("incompatible reference")
    return y[keep]


def arrays(p, b, training=False):
    x, scene, n, *other = read(p, b, training)
    g = boundaries(p)[0]
    keep = usable(p)[g] if training else np.ones(len(g), bool)
    st, active, get = edges(x, n)
    peak = np.maximum.reduceat(x, st)[active]
    z = np.column_stack([x, x - peak, scene[active], x.std(1), x.mean(1)])
    side = np.stack(
        [np.column_stack([get(s), get(2 * s), get(s) - x]) for s in (-1, 1)], 1
    )
    raw = features(p)[keep]
    if len(z) != len(raw):
        raise ValueError("bad alignment")
    both = np.concatenate([side, raw], axis=-1)
    if not training:
        return z, both, n
    y, c, w = other
    t = labels(p, keep)
    np.testing.assert_array_equal(t > 0, y)
    return z, both, n, t, c, w


def vectors(a, b, style, reverse):
    if style == "scores":
        b = b[:, :, :15]
    mask = np.asarray(reverse)
    if mask.ndim == 0:
        b = b[:, ::-1] if mask else b
    else:
        b = np.where(mask[:, None, None], b[:, ::-1], b)
    return np.column_stack([a, b.reshape(len(a), -1), b[:, 0, :26] - b[:, 1, :26]])


def learn(a, b, t, c, w, key, style):
    if style == "inside":
        w = w * np.where(c, 1.0, 0.055)
    models = []
    for j, seed in enumerate(SEEDS):
        flip = np.random.default_rng(seed).random(len(a)) < 0.5
        x = vectors(a, b, style, flip)
        target = np.where(flip, np.array([0, 2, 1, 3])[t], t)
        config = {
            "learning_rate": 0.063,
            "verbosity": -1,
            "num_threads": 2,
            "num_leaves": [9, 13, 17][j],
            "min_data_in_leaf": 32,
            "max_bin": 63,
            "lambda_l2": 3.8,
            "feature_fraction": 0.68,
            "bagging_fraction": 0.86,
            "bagging_freq": 2,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
        }
        if style == "binary":
            target = target > 0
            config.update(objective="binary")
        else:
            config.update(objective="multiclass", num_class=4)
        m = lgb.train(
            config,
            lgb.Dataset(x, label=target, weight=w),
            num_boost_round=[123, 104, 90][j],
        )
        m.save_model(str(MODELS / f"{key}_{style}_{seed}.txt"))
        models.append(m)
        print(key, style, seed, time.strftime("%T"), flush=True)
    return models


def predict(v, style, models):
    a, b, n = v
    vals = []
    for flip in [False, True]:
        x = vectors(a, b, style, flip)
        y = np.mean([m.predict(x, num_threads=2, raw_score=True) for m in models], 0)
        if flip and style != "binary":
            y = y[:, [0, 2, 1, 3]]
        vals.append(y)
    z = np.mean(vals, 0)
    if style == "binary":
        return {"binary": z}
    return {style + "_" + k: q for k, q in decode(z, n).items()}


def apply(p, key, styles=STYLES):
    v = arrays(p, key[:1] + "55")
    out = {}
    for style in styles:
        models = [
            lgb.Booster(model_file=str(MODELS / f"{key}_{style}_{seed}.txt"))
            for seed in SEEDS
        ]
        out.update(predict(v, style, models))
    for k, z in out.items():
        assert np.isfinite(z).all()
        np.save(CACHE / p / (key + "_" + k + ".npy"), z.astype("f"))
    return out


def train(key):
    b = key[:1] + "55"
    parts = FAMILIES[b]
    a, r, n, t, c, w = [
        np.concatenate(x)
        for x in zip(*(arrays(p, b, True) for p in parts), strict=True)
    ]
    print(
        key,
        "class counts",
        np.bincount(t),
        a.shape,
        r.shape,
        time.strftime("%T"),
        flush=True,
    )
    vals = {p: arrays(p, b) for p in dev(b)}
    results = {}
    for style in STYLES:
        models = learn(a, r, t, c, w, key, style)
        for p, v in vals.items():
            for k, u in predict(v, style, models).items():
                z = u.astype("f")
                if not np.isfinite(z).all():
                    raise ValueError(k)
                np.save(CACHE / p / (key + "_" + k + ".npy"), z)
                if p != "weak":
                    ok = usable(p)[boundaries(p)[0]]
                    results[k] = stats(z[ok], truth(p)[ok])
                    display(k, results[k])
    if set(results) != set(CASES):
        raise ValueError("outputs")
    save(
        {
            "classes": np.bincount(t).tolist(),
            "files": len(n),
            "parts": parts,
            "diagnostic": results,
        },
        RES / (key + "_train.json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branches", nargs="+", choices=("b57", "w57"))
    for k in ap.parse_args().branches:
        train(k)
