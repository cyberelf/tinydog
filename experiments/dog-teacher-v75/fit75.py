"""Learn which candidate regions are wholly positive, mixed or wholly negative."""

import argparse
import time

import lightgbm as lgb
import numpy as np
from grid55 import assemble, build, read
from islands75 import BRANCHES, MODELS, RES, STORE, aggregate, pooled, prove, votes
from learning import save
from source55 import FAMILIES


def train(key, x, y, w, three=False):
    models = []
    if not np.isfinite(x).all() or not np.isfinite(w).all() or not w.min() > 0:
        raise ValueError("data")
    print(key, x.shape, np.bincount(y.astype(int)), time.strftime("%T"), flush=True)
    for seed, leaves, rounds in [(7501, 9, 180), (7507, 17, 146), (7517, 29, 113)]:
        dest = MODELS / (key + "_" + str(seed) + ".txt")
        if dest.exists():
            model = lgb.Booster(model_file=str(dest))
        else:
            params = dict(
                objective="multiclass" if three else "binary",
                learning_rate=0.043,
                num_leaves=leaves,
                min_data_in_leaf=32,
                lambda_l2=5.0,
                max_bin=95,
                feature_fraction=0.57,
                feature_fraction_bynode=0.74,
                bagging_fraction=0.85,
                bagging_freq=3,
                verbosity=-1,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                seed=seed,
            )
            if three:
                params.update(num_class=3)
            data = lgb.Dataset(x, label=y.astype(int), weight=w)
            model = lgb.train(params, data, num_boost_round=rounds)
            model.save_model(str(dest))
        if model.num_feature() != x.shape[1]:
            raise ValueError("columns")
        models.append(model)
    return models


def predict(x, models):
    return np.mean([m.predict(x, raw_score=True, num_threads=2) for m in models], 0)


def fit(key):
    label, parts = BRANCHES[key]
    x, a, n, y, _, w = assemble(FAMILIES[label], label)
    test = {p: read(p, label) for p in parts}
    preds = {p: {"average": test[p][0].mean(1)} for p in parts}
    meta = {}
    for style in ("main", "diverse"):
        v, t, k = aggregate(x, a, n, y, w, style)
        meta[style] = dict(
            regions=len(t),
            none=int((t == 0).sum()),
            mixed=int((t == 1).sum()),
            full=int((t == 2).sum()),
        )
        models = train(key + "_" + style + "_regions", v, t, k, True)
        for p, (xx, aa, nn) in test.items():
            u, b = votes(xx, aa, nn, style, models)
            out = preds[p]
            out[style + "_prob"] = u
            out[style + "_prior"] = out["average"] + b
        del models, v, t, k
    for style in ("scores", "main", "diverse"):

        def view(r, a, n):
            return (
                build(r, a, n)["shape"] if style == "scores" else pooled(r, a, n, style)
            )

        features = view(x, a, n)
        models = train(key + "_" + style, features, y, w)
        for p, args in test.items():
            preds[p][style] = predict(view(*args), models)
        del models, features
    save(meta, RES / (key + "_train.json"))
    for p, data in preds.items():
        data["mixture"] = np.mean(
            [data[k] for k in ("main", "main_prob", "diverse", "diverse_prob")], axis=0
        )
        if not all(np.isfinite(z).all() for z in data.values()):
            raise ValueError("scores")
        np.savez(STORE / (p + ".npz"), **data)
        print("scored", p, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=BRANCHES)
    for f in (RES, MODELS, STORE):
        f.mkdir(exist_ok=True)
    save(prove(), RES / "proof75.json")
    for key in ap.parse_args().keys:
        fit(key)
