"""Development-only optimization. No benchmark truth or benchmark filenames accepted."""

import json
from pathlib import Path

import numpy as np
from baselines import report, training_truth
from cache11 import index
from catboost import CatBoostClassifier
from frames import CACHE
from sklearn.metrics import average_precision_score
from tables11 import layout

ROOT = Path(__file__).resolve().parent
TRAIN = ("room", "strong", "extra", "weak", "animal")
DEV = ("cal", "valid")


def cert(name, parts):
    if not set(parts).issubset(TRAIN):
        raise ValueError((name, parts))


def save(record, dest):
    dest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def catfit(x, y, w, seed, depth, iterations, lr=0.055):
    m = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=lr,
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=6.0,
        rsm=0.56,
        random_strength=1.0,
        border_count=96,
    )
    m.fit(x, y.astype("int32"), sample_weight=w)
    return m


def balance(d):
    p, r = d["precision"], d["recall"]
    return 0.7 * min(p, r) + 0.3 * d["f1"]


def threshold(z, y):
    # Do not break ties. Require robustness to small threshold errors.
    grid = np.arange(-4, 4.001, 0.025)
    tp = y.sum() - np.searchsorted(np.sort(z[y]), grid)
    fp = (~y).sum() - np.searchsorted(np.sort(z[~y]), grid)
    p = tp / np.maximum(tp + fp, 1)
    r = tp / y.sum()
    f = 2 * tp / (y.sum() + tp + fp)
    raw = 0.7 * np.minimum(p, r) + 0.3 * f
    smooth = np.convolve(raw, np.ones(11) / 11, "valid")
    k = int(np.argmax(smooth))
    cut = float(np.round(grid[k + 5], 4))
    return cut, float(smooth[k])


def stats(z, y):
    cut, s = threshold(z, y)
    return dict(
        score=s,
        cut=cut,
        dev=report(y, z >= cut),
        ap=float(average_precision_score(y, z)),
    )


def display(key, obj):
    print(
        key,
        "%.2f" % obj["cut"],
        " ".join("%.2f" % (100 * obj["dev"][v]) for v in ("precision", "recall", "f1")),
        "AP %.2f" % (100 * obj["ap"]),
        flush=True,
    )


def train_xy(part, mode, columns):
    cert("train_xy", [part])
    x = np.column_stack([np.load(CACHE / part / (c + ".npy")) for c in columns])
    w = np.ones(len(x))
    if part == "weak":
        raise ValueError("Only weak file annotations")
    y = training_truth(part)
    groups = layout(index(part)["files"])[0]
    if mode in ("conditional", "near"):
        present = np.maximum.reduceat(y, np.r_[0, np.flatnonzero(np.diff(groups)) + 1])[
            groups
        ]
        if mode == "conditional":
            return x[present], y[present], w[present]
        w[~present] = 0.08
    elif mode == "expanded":
        if part in ("room", "extra"):
            narrow = training_truth(part, "original")
            # Give broader annotations weight, retain higher reliability for the original ones.
            w[y & ~narrow] = 0.8
        if part == "extra":
            w *= np.where(y, 1, 0.22)
    elif mode == "full":
        if part == "extra":
            w *= np.where(y, 1, 0.32)
    elif mode == "central":
        # Lower weights on label edges, not on isolated short vocalizations.
        i = np.arange(len(y))
        l = np.maximum(0, i - 1)
        r = np.minimum(len(i) - 1, i + 1)
        dep = (groups[l] == groups) & (groups[r] == groups)
        w[(y[l] != y[r]) & dep] = 0.75
    elif mode != "broad":
        raise ValueError(mode)
    return x, y, w


def fit(cfg):
    parts = cfg["parts"]
    dev = cfg["dev"]
    name = cfg["name"]
    cols = cfg["cols"]
    cert(name, parts)
    if dev not in DEV:
        raise ValueError(dev)
    x, y, w = [
        np.concatenate(a)
        for a in zip(*(train_xy(p, cfg["mode"], cols) for p in parts), strict=True)
    ]
    xv = np.column_stack([np.load(CACHE / dev / (c + ".npy")) for c in cols])
    yv = training_truth(dev)
    print(name, x.shape, int(y.sum()), flush=True)
    pred = []
    configs = []
    for seed, depth, it in cfg.get(
        "seeds", [(1101, 5, 250), (1103, 6, 290), (1109, 7, 325)]
    ):
        clf = catfit(x, y, w, seed, depth, it)
        model_name = f"{name}_{seed}.cbm"
        clf.save_model(str(ROOT / "models" / model_name))
        pred.append(clf.predict(xv, prediction_type="RawFormulaVal", thread_count=3))
        d = stats(np.mean(pred, axis=0), yv)
        display(name + " " + str(seed), d)
        configs.append(dict(file=model_name, iterations=it, depth=depth, seed=seed))
    p = np.mean(pred, axis=0)
    result = dict(cfg=cfg, heads=configs, metrics=stats(p, yv))
    save(result, ROOT / "results" / (name + ".json"))
    np.save(CACHE / dev / (name + ".npy"), p)
    return result


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:]:
        if part not in ("room", "strong"):
            raise ValueError(part)
        fit(
            dict(
                parts=[part],
                dev="cal" if part == "room" else "valid",
                name="context_" + part,
                cols=["basic", "compact"],
                mode="broad",
            )
        )
