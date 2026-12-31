"""Acoustic recording-level gate. Fit thresholds on four folds, score disjoint clips on the fifth."""

import json

import numpy as np
from cache11 import CACHE, index
from learning import ROOT, report, save, training_truth
from sklearn.model_selection import StratifiedKFold
from tables11 import layout


def load(part, k):
    return np.load(CACHE / part / (k + ".npy")).astype("d")


def split(y):
    folds = np.zeros(len(y), int)
    for k, (_, out) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1187).split(y, y)
    ):
        folds[out] = k
    return folds


def gridscore(z, y, grid):
    tp = y.sum() - np.searchsorted(np.sort(z[y]), grid)
    fp = (~y).sum() - np.searchsorted(np.sort(z[~y]), grid)
    p = tp / np.maximum(tp + fp, 1)
    r = tp / y.sum()
    f = 2 * tp / (y.sum() + tp + fp)
    return 0.6 * np.minimum(p, r) + 0.4 * f


def smooth(x):
    return np.convolve(x, np.ones(7) / 7, "valid")


def gate_fit(c, w, cy, wy):
    grid = np.arange(-50, 51) * 0.08
    best = None
    for weight in [0, 0.25, 0.5, 0.75, 1.0]:
        # Equal influence for the two independently assembled development sets.
        a = c[:, 0] * weight + c[:, 1] * (1 - weight)
        b = w[:, 0] * weight + w[:, 1] * (1 - weight)
        u, v = gridscore(a, cy, grid), gridscore(b, wy, grid)
        score = smooth(0.5 * u + 0.5 * v)
        i = score.argmax()
        if best is None or score[i] > best[0]:
            best = (float(score[i]), dict(weight_mobile=weight, cut=float(grid[i + 3])))
    return best[1]


def gate_score(s, cfg):
    w = cfg["weight_mobile"]
    return w * s[:, 0] + (1 - w) * s[:, 1] - cfg["cut"]


def scene_matrix(part):
    return np.column_stack(
        [load(part, "scene_" + s + "_curated") for s in ["mobile", "full"]]
    )


def gate_data():
    cal = scene_matrix("cal")
    weak = scene_matrix("weak")
    y = training_truth("cal")
    g = layout(index("cal")["files"])[0]
    cy = np.maximum.reduceat(y, np.r_[0, np.flatnonzero(np.diff(g)) + 1])
    wy = np.array(
        [
            "Dog" in d["weak"]
            for d in json.loads((CACHE / "weak" / "supervision.json").read_text())
        ]
    )
    return cal, weak, cy, wy, g, y


def gate_oof():
    cal, weak, cy, wy, g, y = gate_data()
    fc = split(cy)
    fw = split(wy)
    pred = [np.zeros(len(cy)), np.zeros(len(wy))]
    details = []
    for k in range(5):
        a, b = fc != k, fw != k
        cfg = gate_fit(cal[a], weak[b], cy[a], wy[b])
        pred[0][~a] = gate_score(cal[~a], cfg)
        pred[1][~b] = gate_score(weak[~b], cfg)
        details.append(cfg)
    out = dict(
        cal=report(cy, pred[0] >= 0),
        weak=report(wy, pred[1] >= 0),
        folds=details,
        refit=gate_fit(cal, weak, cy, wy),
    )
    return out, pred


def localscores(part):
    d = {
        key: load(part, key)
        for key in ["full_conditional", "extend_room", "context_room", "full_near"]
    }
    unconditional = 0.6 * d["extend_room"] + 0.4 * d["context_room"]
    return np.column_stack([unconditional, d["full_conditional"], d["full_near"]])


def fit_window(x, v, y):
    # Search a small family, smoothing over threshold error and avoiding per-recording calibration.
    best = None
    grid = np.arange(-75, 76) * 0.04
    for weights in [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.5, 0.5, 0),
        (0.5, 0, 0.5),
        (0, 0.5, 0.5),
        (0.33, 0.34, 0.33),
    ]:
        raw = x @ np.array(weights)
        for gate in ["strict", "soft", "boost", "off"]:
            z = adjust(raw, v, gate)
            u = smooth(gridscore(z, y, grid))
            i = u.argmax()
            if best is None or u[i] > best[0]:
                best = (
                    float(u[i]),
                    dict(weights=list(weights), gate=gate, cut=float(grid[i + 3])),
                )
    return best[1]


def adjust(raw, v, gate):
    if gate == "strict":
        return np.where(v >= 0, raw, -15.0)
    if gate == "soft":
        return raw + 0.85 * np.minimum(v, 0)
    if gate == "boost":
        return raw + 0.45 * np.clip(v, -6, 2)
    if gate == "off":
        return raw
    raise ValueError(gate)


def decide(x, v, cfg):
    return adjust(x @ cfg["weights"], v, cfg["gate"]) - cfg["cut"]


def window_oof():
    cal, weak, cy, wy, g, y = gate_data()
    fc = split(cy)
    fw = split(wy)
    x = localscores("cal")
    out = np.zeros(len(x))
    detail = []
    base = np.zeros(len(x))
    strict = np.zeros(len(x))
    for k in range(5):
        a, b = fc != k, fw != k
        ph = gate_fit(cal[a], weak[b], cy[a], wy[b])
        v = gate_score(cal, ph)[g]
        take = a[g]
        cfg = fit_window(x[take], v[take], y[take])
        out[~take] = decide(x[~take], v[~take], cfg)
        detail.append(dict(presence=ph, local=cfg))
        for name, res, score in [
            ("base", base, x[:, 0]),
            ("filtered", strict, adjust(x[:, 1], v, "strict")),
        ]:
            grid = np.arange(-75, 76) * 0.04
            cut = grid[3 + smooth(gridscore(score[take], y[take], grid)).argmax()]
            res[~take] = score[~take] - cut
    opt = gate_fit(cal, weak, cy, wy)
    final = fit_window(x, gate_score(cal, opt)[g], y)
    return dict(
        folds=detail,
        plain=report(y, base >= 0),
        conditional=report(y, strict >= 0),
        selected=report(y, out >= 0),
        refit=final,
    )


def main():
    a, b = gate_oof()
    print("scene", a, flush=True)
    c = window_oof()
    print({k: v for k, v in c.items() if k != "folds"}, flush=True)
    save(dict(files=a, windows=c), ROOT / "results" / "threshold_validation.json")


if __name__ == "__main__":
    main()
