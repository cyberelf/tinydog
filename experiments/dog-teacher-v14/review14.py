"""Supplementary listening judgments on inputs from channels never used for evaluation.
All times are approximate. Uncertain recordings and a margin around clip boundaries
get zero training weight, without changing reference data or evaluation decisions.
"""

import argparse
import json
from collections import Counter

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from clean14 import unique_reviews, usable
from fit12 import boundaries
from learn13 import BASE, SEEDS, matrix, score_model, truth
from learning import catfit, display, save, stats

from domain14 import MODEL, RES, ROOT


def supervision(limit):
    p = "supplement"
    g, st = boundaries(p)
    ids = set()
    cnt = Counter()
    x = index(p)["files"]
    w = np.zeros(len(g), dtype="f")
    label = np.zeros(len(g), dtype=bool)
    listed = (ROOT / "listened14.txt").read_text().strip().splitlines()[:limit]
    if len(listed) != limit:
        raise ValueError("incomplete review")
    for line in listed:
        i, kind, t = line.split()
        i = int(i)
        if i in ids or i < 0 or i >= len(x):
            raise ValueError("repeated id")
        ids.add(i)
        cnt[kind] += 1
        if t == "?":
            continue
        sl = g == i
        starts = (np.flatnonzero(sl) - st[i]) * 0.5
        if t == "-":
            w[sl] = 0.65 if kind == "breath" else 1.0
            continue
        marks = [tuple(map(float, r.split("-"))) for r in t.split(",")]
        if any(not (0 <= a < b <= x[i][1] / 16000 + 0.0051) for a, b in marks):
            raise ValueError(line)
        touch = np.maximum.reduce(
            [np.minimum(starts + 1, b) - np.maximum(starts, a) for a, b in marks]
        )
        label[sl] = touch > 0
        confidence = np.where((touch > 0.07) | (touch < -0.10), 1.0, 0.0)
        w[sl] = confidence * (0.65 if kind == "growl" else 1.0)
    if limit > 100:
        confident = set(np.unique(g[w > 0]).tolist())
        allowed = unique_reviews(confident) & set(np.flatnonzero(usable(p)).tolist())
        w[~np.isin(g, list(allowed))] = 0
    summary = dict(
        files=len(ids),
        strata=dict(cnt),
        positive=int((label & (w > 0)).sum()),
        negative=int((~label & (w > 0)).sum()),
        excluded=int(np.isin(g, list(ids)).sum() - (w > 0).sum()),
    )
    if limit > 100:
        summary.update(
            confident_files=len(confident), de_duplicated=len(confident) - len(allowed)
        )
    return label, w, summary


def fit(n, scale=1.0):
    key = f"b14_review{n}_x{int(scale * 100)}"
    y, w, summary = supervision(n)
    print(key, summary, flush=True)
    f = matrix("supplement", BASE)
    train = matrix("strong", BASE)
    valid = matrix("valid", BASE)
    target = truth("strong")
    gold = truth("valid")
    keep = w > 0
    assert usable("strong").all()
    X = np.vstack([train, f[keep]])
    labels = np.r_[target, y[keep]]
    weights = np.r_[np.ones(len(target), dtype="f"), scale * w[keep]]
    out, models = [], []
    for seed, depth, it in SEEDS:
        head = catfit(X, labels, weights, seed, depth, it)
        file = key + "_" + str(seed) + ".cbm"
        head.save_model(str(MODEL / file))
        models.append(file)
        out.append(score_model(head, valid))
        display(f"{key} {seed}", stats(np.mean(out, axis=0), gold))
    pred = np.mean(out, axis=0).astype("f")
    np.save(CACHE / "valid" / (key + ".npy"), pred)
    save(
        dict(
            cfg=dict(cols=BASE, limit=n, scale=scale),
            summary=summary,
            heads=models,
            metrics=stats(pred, gold),
        ),
        RES / (key + ".json"),
    )


def apply(p, key):
    obj = json.loads((RES / (key + ".json")).read_text())
    f = matrix(p, obj["cfg"]["cols"])
    v = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODEL / z)), f)
            for z in obj["heads"]
        ],
        axis=0,
    ).astype("f")
    np.save(CACHE / p / (key + ".npy"), v)
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("limit", type=int)
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0])
    a = ap.parse_args()
    for scale in a.scale:
        fit(a.limit, scale)
