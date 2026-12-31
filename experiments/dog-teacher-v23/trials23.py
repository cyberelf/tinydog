"""Blind-by-dog play sessions. Split by subject before fitting any calibration.
Only downstream feature-learning sees the training dogs. Frozen controls predate this dataset.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from cache11 import CACHE, index
from control19 import labels
from events19 import sessions, read, TASKS, intervals
from files19 import RES as R19
from fit12 import boundaries, load
from learner14 import BASE
from learning import report, save
from targets import wins

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"


def timeline():
    screen = json.loads((R19 / "screen19.json").read_text())
    if screen["excluded"]:
        raise ValueError("need to re-screen")
    g, st = boundaries("play")
    group = np.array([r[1] for r in sessions()])[g]
    if len(set(group)) != 17:
        raise ValueError("wrong animal index")
    fold = np.full(len(g), -1)
    for i, (tr, val) in enumerate(GroupKFold(n_splits=5).split(g, groups=group)):
        assert not set(group[tr]) & set(group[val])
        fold[val] = i
    if np.any(fold < 0) or not np.array_equal(fold[st][g], fold):
        raise ValueError("cross-fold contamination")
    dogs = np.unique(group, return_inverse=True)[1]
    return fold, dogs, g


def baseline():
    c = json.loads((R19 / "transfer19.json").read_text())
    z = load("play", "w14_all") - c["w14_all"]["cut"]
    if report(labels("broad"), z >= 0) != c["w14_all"]["score"]:
        raise ValueError("wrong control")
    return z


def features(p, kind):
    if kind == "old":
        return np.column_stack([load(p, k) for k in BASE])
    if kind == "grid":
        return load(p, "grid21_2")
    if kind == "both":
        return np.column_stack([features(p, "old"), features(p, "grid")])
    if kind == "rhythm":
        from rhythm23 import make

        return make(p)
    if kind == "added":
        return np.column_stack([features(p, "grid"), features(p, "rhythm")])
    raise ValueError(kind)


def teacher(codes, layer=3):
    if codes in TASKS:
        return labels(codes, layer)
    data = read()
    return np.concatenate(
        [
            wins(intervals(r[layer], codes, v[1]), v[1])
            for r, v in zip(data, index("play")["files"], strict=True)
        ]
    )


def model(x, y, w, seed, n=145, leaves=15):
    task = dict(
        objective="binary",
        metric="binary_logloss",
        num_threads=2,
        verbosity=-1,
        num_leaves=leaves,
        learning_rate=0.055,
        feature_fraction=0.48,
        bagging_fraction=0.82,
        bagging_freq=2,
        min_data_in_leaf=35,
        lambda_l2=5.0,
        max_bin=63,
        deterministic=True,
        force_col_wise=True,
        seed=seed,
    )
    return lgb.train(
        task, lgb.Dataset(x, label=y.astype("i"), weight=w), num_boost_round=n
    )


def predict(tree, x):
    return tree.predict(x, num_threads=2, raw_score=True).astype("f")


def score(z, y, extras, splits):
    pred = z >= 0
    fold, dog, g = splits
    summary = dict(overall=report(y, pred), folds=[], dogs=[], types={})
    for groups, key in [(fold, "folds"), (dog, "dogs")]:
        for k in sorted(set(groups)):
            m = groups == k
            summary[key].append(dict(total=int(m.sum()), **report(y[m], pred[m])))
    for k, m in extras.items():
        summary["types"][k] = dict(
            n=int(m.sum()),
            alerts=int(pred[m].sum()),
            positive=int(y[m].sum()),
            errors=int((pred[m] != y[m]).sum()),
        )
    return summary


def extra():
    y = labels("broad")
    voice = labels("vocal")
    return dict(
        bark=labels("bark"),
        pant_alone=labels("pant") & ~voice,
        vocal=voice,
        growl=labels("growl"),
        grunt=labels("grunt"),
        human_alone=labels("human") & ~y,
        background=~labels("human") & ~y,
    )


def train(kind, task, agreement=False):
    name = kind + "_" + task + ("_agree" if agreement else "")
    path = RES / (name + ".json")
    if path.exists():
        return
    x = features("play", kind)
    y = teacher(task)
    w = np.ones(len(y))
    if agreement:
        w *= np.where(y == teacher(task, 2), 1.0, 0.22)
    splits = timeline()
    fold, _, _ = splits
    oof = np.full(len(y), np.nan, dtype="f")
    t = time.time()
    for k in range(5):
        tr = fold != k
        test = fold == k
        m = model(x[tr], y[tr], w[tr], 2311)
        oof[test] = predict(m, x[test])
        print(name, k, round(time.time() - t, 1), time.strftime("%T"), flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("missing predictions")
    np.save(CACHE / "play" / ("cv23_" + name + ".npy"), oof)
    broad = labels("broad")
    ref = baseline()
    masks = extra()
    output = dict(
        input=kind, target=task, agreement=agreement, shape=x.shape, variants={}
    )
    for k, z in [
        ("ref", ref),
        ("direct", oof),
        ("either", np.maximum(ref, oof)),
        ("mix", 0.4 * ref + 0.6 * oof),
    ]:
        q = score(z, broad, masks, splits)
        output["variants"][k] = q
        c = q["overall"]
        print(
            name,
            k,
            c["tp"],
            c["fp"],
            c["fn"],
            "%.2f %.2f" % (c["precision"] * 100, c["recall"] * 100),
            q["types"]["pant_alone"]["alerts"],
            q["types"]["human_alone"]["alerts"],
            flush=True,
        )
    output["task_only"] = report(y, oof >= 0)
    save(output, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "views", nargs="+", choices=["old", "grid", "both", "rhythm", "added"]
    )
    ap.add_argument(
        "--target",
        nargs="+",
        choices=["pant", "broad", "vocal", "grunt", "human"],
        default=["broad", "pant"],
    )
    ap.add_argument("--agree", action="store_true")
    a = ap.parse_args()
    for kind in a.views:
        for task in a.target:
            train(kind, task, a.agree)
