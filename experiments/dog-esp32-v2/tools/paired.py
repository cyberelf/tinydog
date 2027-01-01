"""Paired bootstrap of historical V2 minus V1 F1, resampling source groups."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPS = 10000
SEED = 71802


def groups(version, directory=None):
    data = defaultdict(list)
    directory = directory or ROOT / f"dog-esp32-v{version}" / "results"
    with (directory / "groups.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] not in ("test", "fresh", "anonymous72"):
                continue
            key = row["model"]
            if row["mode"] != ("preset" if key in ("voice", "home") else "common"):
                continue
            values = data[key, row["split"]]
            assert int(row["group"]) == len(values)
            values.append([int(row[x]) for x in ("tp", "fp", "fn", "tn")])
    return {k: np.asarray(v, dtype=np.int64) for k, v in data.items()}


def f1(x):
    tp, fp, fn, _ = x.T
    return 200 * tp / (2 * tp + fp + fn)


def paired():
    return compare(groups(1), groups(2))


def compare(a, b):
    assert a.keys() == b.keys()
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "replicates": REPS, "delta_f1_pp": {}}
    for split in ("test", "fresh", "anonymous72"):
        keys = sorted(k for k in a if k[1] == split)
        n = len(a[keys[0]])
        for k in keys:
            assert len(a[k]) == len(b[k]) == n
            assert np.array_equal(a[k][:, :2] + a[k][:, 2:], b[k][:, :2] + b[k][:, 2:])
        table = np.stack([v[k] for k in keys for v in (a, b)], 1).reshape(n, -1)
        draws = []
        for _ in range(REPS // 250):
            weights = rng.multinomial(n, np.full(n, 1.0 / n), size=250)
            scores = f1((weights @ table).reshape(-1, 4)).reshape(250, len(keys), 2)
            draws.append(scores[:, :, 1] - scores[:, :, 0])
        lo, hi = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
        out["delta_f1_pp"][split] = {
            k[0]: {
                "estimate": float(f1(b[k].sum(0)) - f1(a[k].sum(0))),
                "lo": float(lo[i]),
                "hi": float(hi[i]),
                "groups": n,
            }
            for i, k in enumerate(keys)
        }
    return out


if __name__ == "__main__":
    print(json.dumps(paired(), indent=2))
