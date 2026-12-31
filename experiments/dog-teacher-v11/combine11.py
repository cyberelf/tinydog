"""Non-negative logit stacking and group-held-out threshold checks.

All models mixed by learned weights must have been fitted before evaluation
on the development sources. Historical calibration heads are compared separately.
"""

import json

import numpy as np
from cache11 import CACHE, index
from dense11 import combined as combine_dense
from gate11 import gate_oof, gate_score, load, scene_matrix
from learning import DEV, ROOT, report, save, threshold, training_truth
from scipy.optimize import minimize
from scipy.special import expit
from sequence11 import combined as combine_seq
from sklearn.model_selection import StratifiedGroupKFold
from tables11 import layout


def primary(part, name):
    if name.startswith("legacy_"):
        with np.load(CACHE / part / "legacy.npz") as legacy:
            return 3.5 * legacy[name[7:]].astype("d")
    if name.startswith("peak_"):
        return load(part, "event_" + name[5:])[:, 0]
    if name == "presence":
        return gate_score(
            scene_matrix(part),
            json.loads((ROOT / "results/threshold_validation.json").read_text())[
                "files"
            ]["refit"],
        )[layout(index(part)["files"])[0]]
    z = load(part, name)
    if name.startswith("dense_"):
        return combine_dense(z)
    if name.startswith("seq_"):
        return combine_seq(z)
    if z.ndim != 1:
        raise ValueError(name)
    return z


def opt(x, y, ridge=0.006):
    # Penalize departures from a broad prior; cap each expert's leverage.
    prior = np.full(x.shape[1], 1 / x.shape[1])

    def fun(w):
        b = w[0]
        z = x @ w[1:] + b
        loss = (np.logaddexp(0, z) - z * y).mean() + ridge * (
            np.sum((w[1:] - prior) ** 2) + 0.03 * b * b
        )
        delta = (expit(z) - y) / len(y)
        grad = np.r_[
            delta.sum() + 0.06 * ridge * b, x.T @ delta + 2 * ridge * (w[1:] - prior)
        ]
        return loss, grad

    r = minimize(
        fun,
        np.r_[0, prior],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0)] + [(0.0, 1.8)] * len(prior),
    )
    if not r.success:
        raise RuntimeError(r.message)
    z = x @ r.x[1:] + r.x[0]
    cut, _ = threshold(z, y)
    return dict(bias=float(r.x[0]), weight=r.x[1:].tolist(), cut=cut)


def run_model(x, cfg):
    return np.clip(x, -7.0, 7.0) @ np.array(cfg["weight"]) + cfg["bias"] - cfg["cut"]


def predict(part, cfg):
    x = np.column_stack([primary(part, name) for name in cfg["members"]])
    return run_model(x, cfg["model"])


def groups(part):
    if part not in DEV:
        raise ValueError(part)
    ref = json.loads((CACHE / part / "supervision.json").read_text())
    g = layout(index(part)["files"])[0]
    return np.asarray([r["source"] for r in ref])[g]


def calibrate(part, key, members, ridge=0.006, keep=True):
    if part not in DEV:
        raise ValueError(part)
    if any(name.startswith("legacy_") or name == "presence" for name in members):
        raise ValueError("calibrated reference excluded from cross fitting")
    y = training_truth(part)
    g = groups(part)
    x = np.column_stack([primary(part, k) for k in members]).clip(-7.0, 7.0)
    assert len(y) == len(x) and np.isfinite(x).all()
    allfit = opt(x, y, ridge)
    z = run_model(x, allfit)
    folds = []
    for seed in [1203, 1213, 1217]:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train, held in cv.split(x, y, g):
            assert not set(g[train]).intersection(g[held])
            cfg = opt(x[train], y[train], ridge)
            oof[held] = run_model(x[held], cfg)
        folds.append(oof)
    held = np.mean(folds, axis=0)
    res = dict(
        name=key,
        dev=part,
        members=members,
        model=allfit,
        penalty=ridge,
        fit=report(y, z >= 0),
        oof=report(y, held >= 0),
        repeats=[report(y, p >= 0) for p in folds],
    )
    if keep:
        save(res, ROOT / "results" / (key + ".json"))
        np.save(CACHE / part / (key + ".npy"), held)
    print(
        key,
        "fit and grouped",
        *[
            "%.2f %.2f %.2f" % (100 * q["precision"], 100 * q["recall"], 100 * q["f1"])
            for q in [res["fit"], res["oof"]]
        ],
        flush=True,
    )
    return res, held


def branch(dev, cols):
    y = training_truth(dev)
    name = "mix_" + dev
    obj, held = calibrate(dev, name, cols)
    print("weight", dict(zip(cols, np.round(obj["model"]["weight"], 3))), flush=True)
    k = "legacy_joint9" if dev == "cal" else "legacy_vocal8"
    ref = primary(dev, k)
    for w in [0, 0.25, 0.5, 0.75, 1.0]:
        v = w * ref + (1 - w) * held
        base = report(y, v >= 0)
        print(
            "legacy share",
            w,
            *[round(100 * base[k], 2) for k in ("precision", "recall", "f1")],
            flush=True,
        )
    if dev == "cal":
        gate = gate_oof()[1][0]
        g = layout(index(dev)["files"])[0]
        for v in [ref, held, 0.5 * (ref + held)]:
            print(
                "subject to clip gate", report(y, (v >= 0) & (gate[g] >= 0)), flush=True
            )
    return obj, held


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("dev", choices=DEV)
    p.add_argument("members", nargs="+")
    arg = p.parse_args()
    branch(arg.dev, arg.members)
