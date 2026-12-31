"""Paired diagnostics. Curve search is allowed only on the Barkopedia validation scores."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from frontend import MIXES, VARIANTS
from sources import BASE, HERE

CONTROL = ("v2_context", "v3_context")
ARCHS = (*CONTROL, "v2_single", "v3_single", "v3_wide")
R = BASE / "results"


def write_json(path, d, create=False):
    with Path(path).open("x" if create else "w") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cuts():
    prev = read_json(BASE / "lock.json")
    cfg = read_json(BASE / "selection.json")
    return {
        k: prev[k[3:]]["thresholds"]["recall90"]
        if k.startswith("v2")
        else cfg[k[3:]]["threshold"]
        for k in ARCHS
    }


def load(part, folder, variants):
    with (R / (part + "_windows.csv")).open() as f:
        rows = list(csv.DictReader(f))
    names = np.array([r["file"] for r in rows])
    offset = np.array([int(r["offset"]) for r in rows])
    labels = np.array([r["dog"] == "1" for r in rows])
    group = np.array([r["group"] for r in rows])
    scores = {}
    for v in variants:
        src = folder / (part + "_" + v + ".npz")
        if v == "raw" and part != "valid":
            src = R / (part + "_scores.npz")
        with np.load(src, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["paths"], names)
            np.testing.assert_array_equal(a["offsets"], offset)
            scores[v] = {k: a[k] for k in ARCHS}
        for z in scores[v].values():
            assert z.shape == labels.shape and np.isfinite(z).all()
    for k, c in cuts().items():
        assert np.array_equal(
            scores["raw"][k] >= c, [r[k + "_hit"] == "1" for r in rows]
        )
    return scores, labels, group, names


def add_mix(scores, key, parts):
    scores[key] = {k: np.mean([scores[v][k] for v in parts], axis=0) for k in ARCHS}


def counts(y, h):
    return np.array([np.sum(y & h), np.sum(~y & h), np.sum(y & ~h)], dtype=int)


def measures(ct):
    tp, fp, fn = ct.T
    return np.stack(
        (
            tp / np.maximum(tp + fp, 1),
            tp / np.maximum(tp + fn, 1),
            2 * tp / np.maximum(2 * tp + fp + fn, 1),
        ),
        axis=-1,
    )


def basic(y, h):
    q = counts(y, h)
    return dict(
        zip(
            ("precision", "recall", "f1", "tp", "fp", "fn"),
            measures(q).tolist() + q.tolist(),
        )
    )


def scan_valid(y, z):
    order = np.argsort(-z)
    a = z[order]
    end = np.flatnonzero(np.r_[a[:-1] != a[1:], True])
    tp = np.cumsum(y[order])[end]
    fp = end + 1 - tp
    fn = y.sum() - tp
    p, r, f = measures(np.column_stack((tp, fp, fn))).T
    i = np.lexsort((f, np.minimum(p, r)))[-1]
    return {
        **basic(y, z >= a[i]),
        "lower": float(min(p[i], r[i])),
        "cut": float(a[i]),
        "dual95": bool(np.any((p >= 0.95) & (r >= 0.95))),
        "recall_at_precision95": float(r[p >= 0.95].max(initial=0)),
        "precision_at_recall95": float(p[r >= 0.95].max(initial=0)),
    }


def ranking(folder):
    scores, y, _, _ = load("valid", folder, VARIANTS)
    t = cuts()
    rank = {
        v: sum(basic(y, scores[v][k] >= t[k])["f1"] for k in CONTROL) / len(CONTROL)
        for v in VARIANTS
        if v != "raw"
    }
    winner = max(rank, key=rank.get)
    return {
        "selected": winner,
        "f1_mean": rank,
        "cutoffs": t,
        "protocol": digest(HERE / "protocol.json"),
        "inputs": {v: digest(folder / ("valid_" + v + ".npz")) for v in VARIANTS},
    }


def lock(folder):
    m = ranking(folder)
    m["frozen_utc"] = datetime.now(UTC).isoformat()
    write_json(folder / "selection.json", m, True)
    print(m["selected"], flush=True)


def boot_samples(y, h, inverse, ng):
    # All candidates use identical draws for the same source groups.
    ct = np.stack(
        [
            np.bincount(inverse, weights=a, minlength=ng)
            for a in (y & h, ~y & h, y & ~h)
        ],
        axis=1,
    )
    rng = np.random.default_rng(73031)
    dist = np.concatenate(
        [ct[rng.integers(ng, size=(100, ng))].sum(1) for _ in range(40)]
    )
    return measures(dist)


def summarize(folder, part):
    if part == "valid":
        variants = VARIANTS
    else:
        chosen = read_json(folder / "selection.json")["selected"]
        variants = list(
            dict.fromkeys(["raw", chosen] + (["rms"] if part == "cal" else []))
        )
    scores, y, group, names = load(part, folder, variants)
    if part == "valid":
        for k, v in MIXES.items():
            add_mix(scores, k, v)
    else:
        for v in variants[1:]:
            add_mix(scores, "raw_" + v, ("raw", v))
    keys, inv = np.unique(group, return_inverse=True)
    levels = read_json(folder / (part + "_levels.json"))
    assert set(levels) == set(names)
    quiet = np.array([levels[n] < -40 for n in names])
    summary = {
        "files": len(levels),
        "groups": len(keys),
        "windows": len(y),
        "dog": int(y.sum()),
        "quiet_files": sum(v < -40 for v in levels.values()),
        "quiet_windows": int(quiet.sum()),
        "quiet_dog": int(y[quiet].sum()),
        "metrics": {},
    }
    for k, cut in cuts().items():
        m = {}
        raw = scores["raw"][k] >= cut
        ref = boot_samples(y, raw, inv, len(keys))
        for v, source in scores.items():
            z = source[k]
            hit = z >= cut
            a = basic(y, hit)
            if part == "valid":
                a["validation_scan"] = scan_valid(y, z)
            a["below_minus40"] = basic(y[quiet], hit[quiet])
            a["other"] = basic(y[~quiet], hit[~quiet])
            a["recovered"] = int(np.sum(hit & y & ~raw))
            a["new_misses"] = int(np.sum(~hit & y & raw))
            a["new_false_alarms"] = int(np.sum(hit & ~y & ~raw))
            a["cleared_false_alarms"] = int(np.sum(~hit & ~y & raw))
            if v != "raw":
                diff = boot_samples(y, hit, inv, len(keys)) - ref
                a["paired_delta_95"] = dict(
                    zip(
                        ("precision", "recall", "f1"),
                        np.quantile(diff, [0.025, 0.975], axis=0).T.tolist(),
                    )
                )
            m[v] = a
        summary["metrics"][k] = m
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["lock", "report", "check"])
    parser.add_argument("--dest", type=Path, default=Path("scores"))
    parser.add_argument("--parts", nargs="+", default=["valid", "cal", "test"])
    args = parser.parse_args()
    root = args.dest
    if args.op == "lock":
        return lock(root)
    locked = read_json(root / "selection.json")
    for k, v in ranking(root).items():
        assert locked[k] == v, k
    for part in args.parts:
        d = summarize(root, part)
        path = root / (part + "_report.json")
        if args.op == "check":
            assert d == read_json(path), part
            print(part, "verified", d["windows"])
            continue
        write_json(path, d)
        for k in CONTROL:
            for v, m in d["metrics"][k].items():
                q = m["below_minus40"]
                o = m.get("validation_scan", {}).get("lower", 0)
                print(
                    f"{part} {k} {v:10} {m['precision'] * 100:5.2f} {m['recall'] * 100:5.2f} {m['f1'] * 100:5.2f} FP{m['fp']:4} FN{m['fn']:4} quiet FP{q['fp']:3} FN{q['fn']:3} scan {o * 100:5.2f}"
                )


if __name__ == "__main__":
    main()
