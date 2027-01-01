"""Generate source-disjoint training predictions for the second-stage classifier."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries, feature
from learn13 import truth
from learner14 import BASE, columns, sample
from learning import save
from source55 import FAMILIES, MODELS, RES

RECIPES = {
    "window": (BASE, "broad", "full"),
    "conditional": (BASE, "broad", "conditional"),
    "temporal": (["skill12", "grid21_2"], "broad", "near"),
    "event": (["basic", "additional", "skill12"], "broad", "boundary"),
    "scene": (["scene12"], "dog", "full"),
    "contrast": (["compact", "grid21_2"], "broad", "focus"),
}


def matrix(p, recipe):
    cols, _task, _mode = RECIPES[recipe]
    if cols == ["scene12"]:
        return feature(p, "scene12").astype("f")
    return columns(p, cols)


def dev(branch):
    if branch == "b55":
        return ["valid"]
    if branch == "w55":
        return ["cal", "weak"]
    raise ValueError(branch)


def part(p, recipe):
    if not any(p in s for s in FAMILIES.values()):
        raise ValueError("training data only")
    cols, task, mode = RECIPES[recipe]
    ok = usable(p)
    g = boundaries(p)[0] if task == "broad" else np.arange(len(ok))
    split = np.load(CACHE / p / "split55.npy")
    group = np.load(CACHE / p / "group55.npy")
    if not np.array_equal(ok, split >= 0) or not np.array_equal(ok, group >= 0):
        raise ValueError("changed training set")
    use = ok[g]
    c = {
        "target": task,
        "mode": ("full" if mode == "conditional" else mode),
        "cols": cols,
    }
    x, y, w = sample(p, c)
    if not np.array_equal(y, truth(p, task)[use]):
        raise ValueError("labels")
    if mode == "conditional":
        w *= truth(p, "dog")[g[use]]
    return x, y, w, split[g[use]], group[g[use]], use


def config(recipe, fold):
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.062,
        "num_leaves": 23,
        "min_data_in_leaf": 18,
        "lambda_l2": 4.0,
        "max_bin": 95,
        "feature_fraction": 0.48,
        "bagging_fraction": 0.9,
        "bagging_freq": 3,
        "feature_fraction_bynode": 0.84,
        "verbosity": -1,
        "num_threads": 2,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 5513 + fold + 100 * list(RECIPES).index(recipe),
    }


def predict(model, x):
    return model.predict(x, raw_score=True, num_threads=2)


def model_path(branch, recipe, fold):
    return MODELS / (branch + "_" + recipe + "_" + str(fold) + ".txt")


def infer(p, branch, recipe):
    x = matrix(p, recipe)
    preds = [
        predict(lgb.Booster(model_file=str(model_path(branch, recipe, k))), x)
        for k in range(5)
    ]
    # The second stage trains against single-fold predictions. Average logits
    # over out-of-training recordings at prediction time only.
    pred = np.mean(preds, axis=0)
    if not np.isfinite(pred).all():
        raise ValueError("inference")
    np.save(CACHE / p / (branch + "_" + recipe + ".npy"), pred)
    return pred


def fit(branch, recipe):
    key = branch + "_" + recipe
    path = RES / (key + ".json")
    parts = FAMILIES[branch]
    rounds = 145 if recipe == "scene" else 205
    cfg = {
        "name": key,
        "rounds": rounds,
        "parts": parts,
        "models": [config(recipe, i) for i in range(5)],
    }
    if path.exists():
        if json.loads(path.read_text())["cfg"] != cfg:
            raise ValueError("changed training")
        return
    start = time.time()
    items = [part(p, recipe) for p in parts]
    masks = [row[-1] for row in items]
    x, y, w, fold, source = [
        np.concatenate(a) for a in list(zip(*items, strict=True))[:5]
    ]
    del items
    print(key, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    z = np.full(len(y), np.nan)
    rows = []
    if not np.isfinite(x).all():
        raise ValueError("nonfinite features")
    for k in range(5):
        use = (fold != k) & (w > 0)
        held = fold == k
        if np.intersect1d(source[held], source[use]).size or np.isfinite(z[held]).any():
            raise ValueError("group isolation")
        booster = lgb.train(
            cfg["models"][k],
            lgb.Dataset(x[use], label=y[use], weight=w[use]),
            num_boost_round=rounds,
        )
        out = model_path(branch, recipe, k)
        booster.save_model(str(out))
        z[held] = predict(booster, x[held])
        reload = lgb.Booster(model_file=str(out))
        np.testing.assert_allclose(
            z[held], predict(reload, x[held]), atol=1e-7, rtol=1e-7
        )
        rows.append(
            {
                "fit": int(use.sum()),
                "score": int(held.sum()),
                "fit_sources": len(np.unique(source[use])),
                "score_sources": len(np.unique(source[held])),
            }
        )
        print(key, k, round(time.time() - start, 1), time.strftime("%T"), flush=True)
        del booster, reload
    if not np.isfinite(z).all():
        raise ValueError("coverage")
    off = 0
    for p, mask in zip(parts, masks, strict=True):
        q = np.full(len(mask), np.nan)
        q[mask] = z[off : off + mask.sum()]
        np.save(CACHE / p / (key + ".npy"), q)
        off += int(mask.sum())
    if off != len(z):
        raise ValueError("slice")
    del x
    for p in dev(branch):
        infer(p, branch, recipe)
    save(
        {
            "cfg": cfg,
            "folds": rows,
            "rows": len(z),
            "positive": int(y.sum()),
            "reload": True,
        },
        path,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branches", nargs="+", choices=FAMILIES)
    ap.add_argument("--recipes", nargs="+", choices=RECIPES, default=list(RECIPES))
    args = ap.parse_args()
    for branch in args.branches:
        for recipe in args.recipes:
            fit(branch, recipe)
