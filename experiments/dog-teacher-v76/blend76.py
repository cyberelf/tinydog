"""Combine two changes in log odds, with or without physically feasible half-second cells."""

from pathlib import Path

import numpy as np
from chain50 import map_sequence
from clean14 import usable
from edges73 import STORE as EDGE
from fit12 import boundaries
from grade74 import calibrate
from grade75 import load as region
from learn13 import truth
from learning import report, save
from record16 import Record
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
STORE = Path("mix76")


def feasible(z, g):
    n = np.bincount(g)
    st = n.cumsum() - n
    valid = np.isfinite(z[st])
    if not np.array_equal(valid[g], np.isfinite(z)):
        raise ValueError("whole files")
    result = z.copy()
    for width in np.unique(n):
        ids = st[(n == width) & valid]
        if not len(ids):
            continue
        loc = ids[:, None] + np.arange(width)
        x = z[loc]
        path = map_sequence(np.zeros((len(ids), width + 1)), x)
        result[loc] = np.where(
            path, np.maximum(abs(x), 1e-7), -np.maximum(abs(x), 1e-7)
        )
    return result


def combine(z, g, t, r):
    a = (t["scene"] - t["independent"]).clip(-3.0, 3.0) * 0.35
    b = (r["main_prior"] - r["average"]).clip(-3.0, 3.0) * 0.35
    region_alt = (r["diverse_prior"] - r["average"]).clip(-3.0, 3.0) * 0.35
    low, high = np.minimum(a, b), np.maximum(a, b)
    same = a * b > 0
    larger = np.where(abs(a) > abs(b), a, b)
    smaller = np.where(abs(a) < abs(b), a, b)
    out = {
        "anchor": z,
        "sequence": z + a,
        "region": z + b,
        "either": z + np.where(z >= 0, low, high),
        "agree": z + np.where(z >= 0, high, low),
        "strong": z + larger,
        "limited": z + np.where(same, smaller, 0.0),
        "sum": z + a + b,
        "mean": z + (a + b) / 2,
        "median": z + np.median(np.stack([a, b, region_alt]), 0),
        "two_regions": z + a + (b + region_alt) / 2,
        "sequence_first": z + a + 0.5 * b,
        "region_first": z + 0.5 * a + b,
        "cancel_only": z + np.minimum(a + b, 0.0),
        "recover_only": z + np.maximum(a + b, 0.0),
    }
    for k in ("sum", "mean", "either", "two_regions", "sequence", "region"):
        out["feasible_" + k] = feasible(out[k], g)
    return out


def frontier(y, z):
    # In-sample diagnostic bound for threshold changes. Never an evaluation score.
    s = np.argsort(-z, kind="stable")
    x = z[s]
    r = y[s].astype(int)
    cuts = np.flatnonzero(np.r_[x[1:] != x[:-1], True])
    tp = np.cumsum(r)[cuts]
    fp = cuts + 1 - tp
    pos = int(y.sum())
    ok = 20 * tp >= 19 * pos
    j = np.flatnonzero(ok)[0]
    k = np.argmax(np.minimum(tp / (cuts + 1), tp / pos))
    return dict(
        min_fp_at_95_recall=int(fp[j]),
        tp_at_first=int(tp[j]),
        passes_some_threshold=bool(np.any(ok & (20 * tp >= 19 * (tp + fp)))),
        best_min=float(min(tp[k] / (cuts[k] + 1), tp[k] / pos)),
    )


def inputs():
    for main in ("valid", "cal"):
        for (p, t), (u, r) in zip(
            calibrate(main), calibrate(main, region), strict=True
        ):
            if p != u or not np.array_equal(t["average"], r["average"], equal_nan=True):
                raise ValueError("calibration control")
            z = np.load(EDGE / ("oof_" + p + ".npy"))
            yield p, z, t, r


def evaluate():
    RES.mkdir(exist_ok=True)
    STORE.mkdir(exist_ok=True)
    writer = Record(ROOT)
    tests = []
    bounds = {}
    for p, z, t, r in inputs():
        g, st = boundaries(p)
        weak = p == "weak"
        y = truth(p, "dog" if weak else "broad")
        ok = usable(p)
        use = ok if weak else ok[g]
        out = combine(z, g, t, r)
        np.savez(STORE / (p + ".npz"), **out)
        data = {}
        val = {}
        for k, x in out.items():
            if not np.array_equal(np.isfinite(x), ok[g]):
                raise ValueError("mask")
            vec = np.maximum.reduceat(x, st) if weak else x
            val[k] = vec
            m = report(y[use], vec[use] >= 0)
            data[k] = dict(metrics=m)
            if weak:
                data[k]["fp_windows"] = int(((x >= 0) & (ok & ~y)[g]).sum())
            else:
                bounds.setdefault(p, {})[k] = frontier(y[use], x[use])
            print(
                p,
                k,
                m["tp"],
                m["fp"],
                m["fn"],
                data[k].get("fp_windows", ""),
                flush=True,
            )
            if k in (
                "either",
                "sum",
                "mean",
                "strong",
                "two_regions",
                "feasible_sum",
                "feasible_either",
                "feasible_two_regions",
            ):
                tests.append((p, "anchor", k))
        save(data, RES / (p + "76.json"))
        for k, m in val.items():
            writer.put(p, k, m, [p + "76", k, "metrics"])
    save(bounds, RES / "frontier76.json")
    writer.finish()
    run(ROOT, tests, "intervals76")


if __name__ == "__main__":
    evaluate()
