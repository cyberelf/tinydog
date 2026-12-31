"""Threshold selection. All operating thresholds are selected on validation only."""

import numpy as np


def report(z, y, threshold):
    p = z >= threshold
    y = y.astype(bool)
    tp = int(np.sum(p & y))
    fp = int(np.sum(p & ~y))
    fn = int(np.sum(~p & y))
    tn = int(np.sum(~p & ~y))
    prec = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "threshold": float(threshold),
        "precision": prec,
        "recall": recall,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def curve(z, y):
    assert np.isfinite(z).all() and len(z) == len(y) and y.sum()
    order = np.argsort(-z)
    q = z[order]
    hits = y[order].astype(float).cumsum()
    i = np.where(np.r_[q[:-1] != q[1:], True])[0]
    return q[i], hits[i] / (i + 1), hits[i] / hits[-1], 2 * hits[i] / (i + 1 + hits[-1])


def choose(z, y):
    cuts, p, r, f = curve(z, y)
    k = np.lexsort((f, np.minimum(p, r)))[-1]
    v = cuts[k]
    cut = float(v) if k == len(cuts) - 1 else (float(v) + float(cuts[k + 1])) / 2
    d = report(z, y, cut)
    d.update(
        balanced=float(min(p[k], r[k])),
        best_f1=float(np.max(f)),
        p_at_r90=float(p[r >= 0.90].max(initial=0)),
        r_at_p90=float(r[p >= 0.90].max(initial=0)),
        recall_cut=float(cuts[np.argmax(np.where(r >= 0.90, p, -1.0))]),
        ap=float(p @ np.diff(np.r_[0, r])),
    )
    return d


def objective(v):
    return 0.55 * v["balanced"] + 0.25 * v["p_at_r90"] + 0.20 * v["best_f1"]


def desc(v):
    return (
        "P={precision:.4f} R={recall:.4f} F1={f1:.4f} AP={ap:.4f} P@90R={p_at_r90:.4f}"
    ).format(**v)
