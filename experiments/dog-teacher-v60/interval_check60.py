"""Independently recount comparison points. Optional group-bootstrap verification."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def folder(i):
    return next(
        (p for p in [BASE / f"dog-teacher-v{i}", BASE / f"v{i}"] if p.is_dir()), None
    )


@lru_cache(None)
def rows(p):
    path = folder(14) / "results" / (p + "_fold14.csv")
    with path.open() as f:
        a = list(csv.DictReader(f))
    return (
        [int(r["actual"]) for r in a],
        [int(r["decision"]) for r in a],
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def rates(t, p, n):
    return (t / max(t + p, 1), t / max(t + n, 1), 2 * t / max(2 * t + p + n, 1))


def sample(version, table, p, key):
    y, a, h = rows(p)
    data = table[p]
    if h != data["sha256"] or len(y) != data["rows"]:
        raise ValueError("rows")
    if "base" in data["changes"]:
        raise ValueError("reserved V14 identifier")
    diff = [] if key == "base" else data["changes"][key]["flip"]
    if len(diff) != len(set(diff)) or any(j < 0 or j >= len(y) for j in diff):
        raise ValueError("index")
    q = a.copy()
    for j in diff:
        q[j] ^= 1
    tp = sum(s * t for s, t in zip(q, y, strict=True))
    return rates(tp, sum(q) - tp, sum(y) - tp), q


def bootstrap(p, bank):
    import numpy as np
    from uncertainty19 import groups_for

    labels, _, _ = rows(p)
    order = {}
    ix = np.asarray([order.setdefault(i, len(order)) for i in groups_for(p)])
    y = np.asarray(labels, bool)
    g = len(order)
    if len(ix) != len(y):
        raise ValueError("group shape")
    # Reconstruct the resampling multiplicities independently of the model code.
    rng = np.random.default_rng(1921)
    mult = np.empty((20000, g), np.float64)
    for start in range(0, len(mult), 250):
        ids = rng.integers(0, g, size=(250, g)) + g * np.arange(250)[:, None]
        mult[start : start + 250] = np.bincount(ids.ravel(), minlength=250 * g).reshape(
            250, g
        )

    def counts(pred):
        z = np.asarray(pred, bool)
        return np.stack(
            [np.bincount(ix[hit], minlength=g) for hit in (z & y, z & ~y, ~z & y)],
            axis=1,
        )

    for j in range(0, len(bank), 24):
        part = bank[j : j + 24]
        s = np.stack([counts(q) for _, a, b in part for q in (a, b)], axis=1)
        t, f, n = (
            (mult @ s.reshape(g, -1))
            .reshape(len(mult), len(part), 2, 3)
            .transpose(3, 0, 1, 2)
        )
        cols = [
            t / np.maximum(1, t + f),
            t / np.maximum(1, t + n),
            2 * t / np.maximum(1, 2 * t + f + n),
        ]
        diff = np.stack([q[:, :, 1] - q[:, :, 0] for q in cols], axis=-1)
        limits = np.quantile(diff, [0.025, 0.975], axis=0)
        for i, (r, _, _) in enumerate(part):
            if r["groups"] != g or r["draws"] != len(mult):
                raise ValueError("group size")
            if r["changed_groups"] != np.count_nonzero(
                (s[:, 2 * i] != s[:, 2 * i + 1]).any(1)
            ):
                raise ValueError("group differences")
            for c, k in enumerate(("precision", "recall", "f1")):
                v = r["differences"][k]["percentile95"]
                np.testing.assert_allclose(v, limits[:, i, c], atol=2e-14, rtol=0)


def check(end=60, full=False):
    work = {"valid": [], "cal": [], "weak": []}
    versions = []
    for i in range(19, end + 1):
        v = folder(i)
        if not v:
            continue
        for path in sorted((v / "results").glob("intervals*.json")):
            data = json.loads((path.parent / "paired.json").read_text())
            versions.append(i)
            cache = {}
            for r in json.loads(path.read_text()):
                p = r["part"]
                a, b = r["left"], r["right"]
                for k in (a, b):
                    if (p, k) not in cache:
                        cache[p, k] = sample(i, data, p, k)
                u, q = cache[p, a]
                z, h = cache[p, b]
                for j, k in enumerate(("precision", "recall", "f1")):
                    t = r["differences"][k]
                    if abs(t["point"] - (z[j] - u[j])) > 2.0e-14:
                        raise ValueError((i, p, a, b, k))
                    lo, hi = t["percentile95"]
                    if not -1.0 <= lo <= hi <= 1.0:
                        raise ValueError("bounds")
                work[p].append((r, q, h))
    if full:
        for p, w in work.items():
            if w:
                bootstrap(p, w)
    print(
        "reports",
        len(versions),
        "point estimates",
        3 * sum(map(len, work.values())),
        "group intervals rechecked",
        full,
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", type=int, default=60)
    ap.add_argument("--bootstrap", action="store_true")
    a = ap.parse_args()
    check(a.end, a.bootstrap)
