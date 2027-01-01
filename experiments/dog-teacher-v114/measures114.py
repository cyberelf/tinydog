"""Evaluation with fixed thresholds, disjoint decision units and clustered intervals."""

from collections import defaultdict

import numpy as np

# V12 quarantine.json. They are score cutoffs, not calibrated probabilities.
CUTS = {"published": 0.7140706502745321, "development": -0.6}
DRAWS = 10000
SEED = 11401


def counts(y, z):
    if y.shape != z.shape or y.dtype != bool or z.dtype != bool or y.ndim != 1:
        raise ValueError("binary vector mismatch")
    return np.asarray([(y & z).sum(), (~y & z).sum(), (y & ~z).sum(), (~y & ~z).sum()])


def ratios(table):
    tp, fp, fn, _ = np.asarray(table).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack(
            [tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)], axis=-1
        )


def report(table, last="tn"):
    """Each row is an independent resampling unit, never a window."""
    a = np.asarray(table, dtype="int64")
    total = a.sum(axis=0)
    keys = ("precision", "recall", "f1")
    result = dict(zip(("tp", "fp", "fn", last), map(int, total), strict=True))
    rng = np.random.default_rng(SEED)
    samples = []
    for i in range(0, DRAWS, 250):
        ids = rng.integers(len(a), size=(min(250, DRAWS - i), len(a)))
        samples.append(ratios(a[ids].sum(axis=1)))
    sampled = np.vstack(samples)
    for j, (key, value) in enumerate(zip(keys, ratios(total), strict=True)):
        ok = sampled[:, j][np.isfinite(sampled[:, j])]
        result[key] = round(float(value), 8) if np.isfinite(value) else None
        result[key + "_95"] = (
            np.quantile(ok, [0.025, 0.975]).round(8).tolist() if len(ok) else None
        )
    return result


def ranking_bound(y, score):
    """All thresholds with recall >= 95% must include at least this many negatives.
    No operating point, tuned prediction or score cutoff is exported.
    """
    n = int(y.sum())
    if not n:
        return None
    k = (95 * n + 99) // 100
    fp = int(np.count_nonzero(score[~y] >= np.partition(score[y], n - k)[n - k]))
    return {
        "needed_tp": k,
        "unavoidable_fp": fp,
        "max_fp_even_at_full_recall": n // 19,
        "precision_upper_bound": round(n / (n + fp), 8),
        "impossible": bool(fp * 19 > n),
    }


def grouped(items):
    """(group, truth vector, raw score vector) entries. Release anonymous counts."""
    y = np.concatenate([v[1] for v in items])
    scores = np.concatenate([v[2] for v in items])
    if not np.isfinite(scores).all() or scores.shape != y.shape or y.dtype != bool:
        raise ValueError("scores")
    result = {
        "units": len(y),
        "positives": int(y.sum()),
        "ranking": ranking_bound(y, scores),
    }
    tables = {}
    for label, cut in CUTS.items():
        bucket = defaultdict(lambda: np.zeros(4, dtype=np.int64))
        for group, truth, score in items:
            bucket[group] += counts(truth, score >= cut)
        table = np.stack(list(bucket.values()))
        if not np.array_equal(table.sum(0), counts(y, scores >= cut)):
            raise ValueError("aggregation")
        result["groups"] = len(table)
        result[label] = report(table)
        tables[label] = table.tolist()
    return result, tables


def coverage(intervals, active):
    """A marked interval is covered iff a positive 40 ms bin has positive overlap."""
    start = np.flatnonzero(active) / 25
    stop = (np.flatnonzero(active) + 1) / 25
    return np.array([np.any((start < b) & (stop > a)) for a, b in intervals], bool)


def bursts(active):
    # Count active runs separated by >= 0.5 s. Each inactive bin is 40 ms.
    where = np.flatnonzero(active)
    return 0 if not len(where) else 1 + int(np.sum((np.diff(where) - 1) * 40 >= 500))
