"""Learn whether the event has crossed an edge, conditional on a change around it."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from edges73 import MODELS, RES, STORE, TRAIN, build
from learning import save

JOBS = {"on_grid": False, "dense": True, "views": True, "signal": True}
PARTS = {"b73": ["strong"], "w73": ["room", "animal", "extra"], "joint73": list(TRAIN)}


def load(p):
    with np.load(STORE / (p + ".npz")) as a:
        return a["x"], a["meta"]


def select(x, tag):
    # 5 scales, 6 statistics and 14 channels. Each set has seven scores and seven acoustic features.
    if x.shape[1] != 658:
        raise ValueError("channels")
    if tag not in ("views", "signal"):
        return x
    k = np.arange(2, 422)
    m = (k - 2) % 14
    q = np.r_[0, 1, k[m < 7] if tag == "views" else k[m >= 7]]
    return x[:, q]


def train(key, tag):
    label = key + "_" + tag
    if (RES / (label + ".json")).exists():
        return
    parts = PARTS[key]
    data = [load(p) for p in parts]
    x, a = [np.concatenate(q) for q in zip(*data, strict=True)]
    y = a[:, 4]
    if not np.isin(y, [0, 1]).all():
        raise ValueError("target")
    scale = np.concatenate(
        [
            np.full(len(a1), w)
            for (_, a1), w in zip(
                data,
                (
                    [1.0, 0.8, 0.55, 0.35]
                    if key == "joint73"
                    else [1.0, 0.65, 0.4][: len(parts)]
                ),
                strict=True,
            )
        ]
    )
    del data
    if not JOBS[tag]:
        grid = a[:, 1] % 5 == 0
        x, y, scale = x[grid], y[grid], scale[grid]
    x = select(x, tag)
    print(label, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    names = []
    for seed, leaves, steps in [(7301, 11, 165), (7307, 21, 140), (7309, 31, 110)]:
        params = dict(
            objective="binary",
            learning_rate=0.055,
            num_leaves=leaves,
            min_data_in_leaf=32,
            lambda_l2=4.5,
            max_bin=96,
            feature_fraction=0.58,
            feature_fraction_bynode=0.74,
            bagging_fraction=0.86,
            bagging_freq=3,
            verbosity=-1,
            num_threads=2,
            deterministic=True,
            force_col_wise=True,
            seed=seed,
        )
        tree = lgb.train(
            params, lgb.Dataset(x, label=y, weight=scale), num_boost_round=steps
        )
        path = MODELS / (label + "_" + str(seed) + ".txt")
        tree.save_model(str(path))
        names.append(path.name)
    save(
        dict(
            key=key,
            tag=tag,
            models=names,
            rows=len(y),
            positive=int(y.sum()),
            features=x.shape[1],
        ),
        RES / (label + ".json"),
    )


def logits(x, key, tag):
    record = json.loads((RES / (key + "_" + tag + ".json")).read_text())
    features = select(x, tag)
    z = np.mean(
        [
            lgb.Booster(model_file=str(MODELS / f)).predict(
                features, raw_score=True, num_threads=2
            )
            for f in record["models"]
        ],
        axis=0,
    )
    if not np.isfinite(z).all():
        raise ValueError("prediction")
    return z.reshape(-1, 2)


def apply(p, key, tag="dense"):
    return logits(build(p)[0], key, tag)


def scores(key, parts):
    for p in parts:
        if p not in ("valid", "cal", "weak"):
            raise ValueError("no training scores")
        x, _ = load(p)
        out = {t: logits(x, key, t) for t in (["dense"] if key == "joint73" else JOBS)}
        np.savez(STORE / (key + "_" + p + ".npz"), **out)
        print("scored", key, p, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=PARTS)
    MODELS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    for k in ap.parse_args().keys:
        for tag in ["dense"] if k == "joint73" else JOBS:
            train(k, tag)
        scores(
            k,
            ["valid"]
            if k == "b73"
            else ["cal", "weak"]
            if k == "w73"
            else ["valid", "cal", "weak"],
        )
