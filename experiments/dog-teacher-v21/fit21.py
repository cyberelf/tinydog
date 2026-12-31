"""Compare two grids with identical data selection. Every union is checked against the original annotations."""

import argparse
import json
import time
import lightgbm as lgb
import numpy as np
from cache11 import CACHE
from learn13 import truth
from halfgrid import half_truth
from learning import stats, display, save
from learner14 import HOUSE
from clean14 import usable
from fit12 import boundaries
from coarse21 import features, layout, MODELS, RES


def configs():
    d = {}
    for k, parts in (("b21", ["strong"]), ("w21", HOUSE)):
        for mode in ("full", "near", "inside", "edge"):
            for size in (1, 2):
                key = k + "_" + mode + str(size)
                d[key] = dict(key=key, parts=parts, mode=mode, size=size)
    return d


def gather(p, c):
    if p not in HOUSE + ["strong"]:
        raise ValueError("train only")
    n = c["size"]

    def labels(t="broad"):
        return half_truth(p, t) if n == 1 else truth(p, t)

    g = layout(p, n)[0]
    y = labels()
    hit = truth(p, "dog")[g]
    w = np.ones(len(g))
    if p == "animal":
        known = labels("bark") | labels("pant") | labels("original")
        w *= np.where(y & ~known, 0.32, 0.75)
        w *= np.where(truth(p, "cat")[g] & hit, 0.3, 1.0)
    if p == "extra":
        w *= np.where(y, 1.0, 0.28)
    if c["mode"] == "near":
        w *= np.where(hit, 1.0, 0.08)
    if c["mode"] == "inside":
        w *= hit
    if c["mode"] == "edge":
        br = (y[1:] != y[:-1]) & (g[1:] == g[:-1])
        w *= np.where(np.r_[br, False] | np.r_[False, br], 2.0, 1.0)
        w *= np.where(hit, 1.0, 0.24)
    ok = usable(p)[g] & (w > 0)
    return features(p, n)[ok].astype("f"), y[ok], w[ok]


def union(z, p, n):
    if n == 2:
        return {"": z}
    g, *_ = layout(p, 1)
    m = g[1:] == g[:-1]
    a = z[:-1][m]
    b = z[1:][m]
    if not np.array_equal(g[:-1][m], boundaries(p)[0]):
        raise ValueError("misalignment")
    high = np.maximum(a, b)
    # Log odds of OR, assuming conditional independence for the second rule only.
    anyhit = np.logaddexp(np.logaddexp(a, b), a + b)
    return {"": high, "_or": anyhit, "_mid": 0.65 * high + 0.35 * anyhit}


def predict(p, c, trees):
    k, n = c["key"], c["size"]
    x = features(p, n).astype("f")
    z = np.mean([m.predict(x, num_threads=2, raw_score=True) for m in trees], 0).astype(
        "f"
    )
    if not np.isfinite(z).all():
        raise ValueError("bad scores")
    np.save(CACHE / p / (k + "_cells.npy"), z)
    u = union(z, p, n)
    for key, v in u.items():
        np.save(CACHE / p / (k + key + ".npy"), v)
    return u


def apply(p, k):
    base = k.removesuffix("_mid").removesuffix("_or")
    f = json.loads((RES / (base + ".json")).read_text())
    trees = [lgb.Booster(model_file=str(MODELS / x)) for x in f["models"]]
    return predict(p, f["cfg"], trees)[k[len(base) :]]


def train(c):
    key = c["key"]
    path = RES / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("config changed")
        return
    x, y, w = [
        np.concatenate(z) for z in zip(*[gather(p, c) for p in c["parts"]], strict=True)
    ]
    print(key, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    models = []
    trees = []
    for seed, leaves, steps in ((2111, 15, 185), (2113, 31, 150), (2129, 11, 250)):
        args = dict(
            objective="binary",
            metric="binary_logloss",
            learning_rate=0.056,
            num_leaves=leaves,
            min_data_in_leaf=28,
            lambda_l2=5.0,
            max_bin=79,
            feature_fraction=0.49,
            bagging_fraction=0.85,
            bagging_freq=3,
            feature_fraction_bynode=0.79,
            verbosity=-1,
            num_threads=2,
            seed=seed,
            deterministic=True,
            force_col_wise=True,
        )
        tree = lgb.train(
            args, lgb.Dataset(x, label=y.astype("i"), weight=w), num_boost_round=steps
        )
        out = key + "_" + str(seed) + ".txt"
        tree.save_model(str(MODELS / out))
        models.append(out)
        trees.append(tree)
    p = "valid" if "strong" in c["parts"] else "cal"
    use = usable(p)[boundaries(p)[0]]
    gold = truth(p)[use]
    scores = {}
    for suffix, z in predict(p, c, trees).items():
        q = stats(z[use], gold)
        display(key + suffix, q)
        scores[key + suffix] = q
    if p == "cal":
        predict("weak", c, trees)
    save(
        dict(cfg=c, models=models, rows=len(y), positives=int(y.sum()), metrics=scores),
        path,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    for k in ap.parse_args().keys:
        train(configs()[k])
