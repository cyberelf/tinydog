"""Paired comparisons at the previous development BA cuts. Never fit on replay scores."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from score_ba import REPLAY, TABLE, count, models, scores
from summary5 import PAIRS as REF

BASE = Path(__file__).resolve().parents[1] / "results"


def grouped(y, p, g):
    return np.stack(
        [
            np.bincount(g[m], minlength=g.max() + 1)
            for m in (p & y, p & ~y, ~p & y, ~p & ~y)
        ],
        axis=1,
    )


def export(path):
    from grade90 import targets

    root = Path(os.environ["P"]).parent
    with TABLE.open() as f:
        rows = {
            (x["model"], x["split"]): x
            for x in csv.DictReader(f)
            if x["rule"] == "dev_ba"
        }
    meta = {k: (d, stem, parts) for k, d, name, stem, parts, _ in models()}
    with (path / "baseline.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "split", "group", "tp", "fp", "fn", "tn"])
        for s in REPLAY:
            y, _, group, *_ = targets(s)
            g = np.unique(group, return_inverse=True)[1]
            for key, old in REF.items():
                d, stem, parts = meta[old]
                if s not in parts:
                    continue
                z, labels = scores(root, d, stem, s)
                assert np.array_equal(y, labels)
                row = rows[old, s]
                t = float(row["threshold"])
                assert all(int(row[k]) == n for k, n in count(z, y, t).items())
                for i, r in enumerate(grouped(y, z >= t, g)):
                    w.writerow([key, s, i, *r])


def load(path):
    table = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["split"] not in REPLAY or r.get("mode", "common") != "common":
                continue
            rows = table.setdefault((r["model"], r["split"]), [])
            assert int(r["group"]) == len(rows)
            rows.append([int(r[k]) for k in ("tp", "fp", "fn", "tn")])
    return {k: np.asarray(r, dtype=np.int64) for k, r in table.items()}


def compare(path):
    old = load(path / "baseline.csv")
    new = load(path / "groups.csv")
    assert new.keys() == old.keys()
    rng = np.random.default_rng(20270102)
    result = {
        "replicates": 10000,
        "seed": 20270102,
        "baseline": REF,
        "delta_ba_pp": {},
        "ba_pct": {},
    }
    for key in REF:
        deltas, estimates = {}, {}
        for s in REPLAY:
            if (key, s) not in new:
                continue
            a, b = old[key, s], new[key, s]
            n = len(a)
            assert np.array_equal(a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:])
            table = np.hstack([a, b])
            arr = [table.sum(0, keepdims=True)]
            for _ in range(40):
                arr.append(rng.multinomial(n, np.full(n, 1 / n), size=250) @ table)
            tp, fp, fn, tn = np.vstack(arr).reshape(-1, 4).T
            assert np.all((tp + fn > 0) & (tn + fp > 0))
            ba = 50 * (tp / (tp + fn) + tn / (tn + fp))
            estimates[s] = ba.reshape(-1, 2)[:, 1]
            deltas[s] = np.diff(ba.reshape(-1, 2), axis=1).ravel()
        for label, draws in (("delta_ba_pp", deltas), ("ba_pct", estimates)):
            if len(draws) == 3:
                draws["two"] = (draws["test"] + draws["fresh"]) / 2
            out = result[label][key] = {}
            for s, v in draws.items():
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                out[s] = {"estimate": float(v[0]), "lo": float(lo), "hi": float(hi)}
    return result


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        folder = Path(os.environ["T"])
        export(folder)
        (folder / "paired.json").write_text(
            json.dumps(compare(folder), indent=2) + "\n"
        )
    else:
        assert compare(BASE) == json.loads((BASE / "paired.json").read_bytes())
        print("Grouped BA intervals reproduced.")
