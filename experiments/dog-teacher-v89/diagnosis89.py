"""Retrospective checks only. Neither thresholds nor per-row metadata are exported."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check88 import read, reference
from grade88 import unseal
from learning import save
from paired88 import predictions

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def frontier(y, z):
    order = np.argsort(-z, kind="stable")
    a = z[order]
    keep = np.flatnonzero(np.r_[a[1:] != a[:-1], True])
    h = np.cumsum(y[order])[keep]
    f = keep + 1 - h
    p = h / (h + f)
    r = h / y.sum()
    return dict(
        min_false_at_target=int(f[20 * h >= 19 * y.sum()].min()),
        max_hit_at_target=int(h[20 * h >= 19 * (h + f)].max(initial=0)),
        best_min=float(np.minimum(p, r).max()),
        possible=bool(np.any((20 * h >= 19 * y.sum()) & (20 * h >= 19 * (h + f)))),
    )


def summarize(y, bank):
    a = np.stack(list(bank.values()), axis=0)
    t = int((a.all(0) & ~y).sum())
    u = int((~a.any(0) & y).sum())
    return dict(
        columns=len(a),
        wrong_when_positive=u,
        wrong_when_negative=t,
        unanimous=int((a.all(0) | ~a.any(0)).sum()),
    )


def controls(path, p, d):
    with (path / "results" / (p + ".csv")).open() as f:
        tab = csv.DictReader(f)
        a = np.array([[int(k) for k in r.values()] for r in tab], int)
    cols = np.stack([d[k] for k in ["i", "g", "j", "overlap", "y"]], axis=1)
    # Different generations flag different pretraining exposure. Keep every row and verify its identity, start, and truth.
    if not np.array_equal(a[:, [0, 1, 2, 4]], cols[:, [0, 1, 2, 4]]):
        raise ValueError("unaligned")
    return a[:, 5:].T.astype(bool)


def category(dist):
    if dist <= 0.10 + 1e-10:
        return "0-100"
    if dist <= 0.25 + 1e-10:
        return "100-250"
    if dist <= 0.5 + 1e-10:
        return "250-500"
    return "over_500"


def timing(z, y, g, t, data):
    m = {"fp": Counter(), "fn": Counter()}
    n = np.bincount(g)
    st = n.cumsum() - n
    for row, i, count in zip(data, st, n, strict=True):
        seg = slice(i, i + count)
        ref = row["reference"]
        if int(i) != i or not np.array_equal(t[seg], np.arange(count)):
            raise ValueError("order")
        pred = z[seg]
        truth = y[seg]
        for j in np.flatnonzero(pred != truth):
            dist = max(
                [min(b, j * 0.5 + 1) - max(a, j * 0.5) for a, b in ref], default=-100
            )
            if (dist > 0) != bool(truth[j]):
                raise ValueError("time")
            if truth[j]:
                m["fn"][category(dist) if pred.any() else "whole"] += 1
            else:
                m["fp"][category(-dist) if truth.any() else "whole"] += 1
    if sum(map(lambda a: sum(a.values()), m.values())) != np.sum(z != y):
        raise ValueError("coverage")
    return m


def report(paths):
    zs = unseal()
    result = {}
    for p, a in zs.items():
        d = reference(p)
        y = np.array(d["y"], bool)
        g = np.array(d["i"])
        n = len(np.unique(g))
        h = predictions(d, read("changes")[p])
        groups = dict(h)
        tables = {"family": summarize(y, groups)}
        for v in (8, 11, 12):
            b = controls(paths[v], p, d)
            for j, z in enumerate(b):
                groups[f"v{v}_{j}"] = z
        tables["including_old_experiments"] = summarize(y, groups)
        times = json.loads((paths[10] / "local" / (p + ".json")).read_text())
        report = {
            k: dict(distance=timing(z, y, g, np.array(d["j"]), times))
            for k, z in h.items()
        }
        for k, z in a.items():
            report[k]["ranking"] = frontier(y, z)
        w = np.bincount(g, weights=h["v87"] != y, minlength=n).astype(int)
        result[p] = dict(
            shared=tables,
            models=report,
            concentration={str(j): int(np.sort(w)[-j:].sum()) for j in (5, 10, 20, 40)},
            with_errors=int((w > 0).sum()),
        )
        print(p, tables, result[p]["concentration"], flush=True)
        for k, m in report.items():
            print(k, m, flush=True)
        if p == "fresh":
            changed = h["v78"] != h["v87"]
            idx = np.flatnonzero(np.bincount(g, weights=changed) > 0)
            out = []
            for i in idx:
                sel = g == i
                out.append(
                    dict(
                        index=int(i),
                        positive=int(y[sel].sum()),
                        lost=int((y[sel] & changed[sel]).sum()),
                        saved=int((~y[sel] & changed[sel]).sum()),
                    )
                )
            result[p]["review"] = out
    save(result, RES / "diagnosis89.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for v in (8, 10, 11, 12):
        parser.add_argument(f"--v{v}", type=Path, required=True)
    args = parser.parse_args()
    report({v: getattr(args, f"v{v}") for v in (8, 10, 11, 12)})
