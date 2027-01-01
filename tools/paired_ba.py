"""Paired BA differences in percentage points, resampling intact source groups."""

import argparse
import csv
from pathlib import Path

import numpy as np
from score_ba import REPLAY, TABLE, models, read, scores, teacher


def groups(part):
    if part == "anonymous72":
        rows = read(teacher(72) / "anonymous72.json")
        ids = [r["group"] for r in rows if r["keep"] for _ in r["truth"]]
    else:
        with (teacher(12) / f"{part}.csv").open() as f:
            ids = [int(r["source"]) for r in csv.DictReader(f)]
    return np.unique(ids, return_inverse=True)[1]


def bootstrap(part, root, rows, rng):
    g = groups(part)
    n = int(g.max()) + 1
    if n != {"test": 84, "fresh": 997, "anonymous72": 642}[part]:
        raise ValueError(f"Unexpected source grouping for {part}")
    cols = {}
    for key, directory, _, stem, splits, _ in models():
        if part not in splits or key not in (
            "ESP1-accuracy",
            "ESP2-compact",
            "ESP1-home",
            "ESP2-home",
        ):
            continue
        z, y = scores(root, directory, stem, part)
        for rule in ("original", "dev_ba"):
            row = rows[key, rule, part]
            p = z >= float(row["threshold"])
            masks = [p & y, p & ~y, ~p & y, ~p & ~y]
            counts = np.stack([np.bincount(g[m], minlength=n) for m in masks], axis=1)
            if counts.sum(0).tolist() != [
                int(row[k]) for k in ("tp", "fp", "fn", "tn")
            ]:
                raise ValueError(f"Replay mismatch for {key} {part} {rule}")
            cols[key if rule == "dev_ba" else key + "-old"] = counts
    mat = np.concatenate(list(cols.values()), axis=1)
    draws = [mat.sum(0, keepdims=True)]
    for _ in range(40):
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=250)
        draws.append(weights @ mat)
    tp, fp, fn, tn = np.vstack(draws).reshape(-1, 4).T
    ba = 50 * (tp / (tp + fn) + tn / (tn + fp))
    return dict(zip(cols, ba.reshape(-1, len(cols)).T, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores_root", type=Path)
    args = parser.parse_args()
    with TABLE.open() as f:
        rows = {(r["model"], r["rule"], r["split"]): r for r in csv.DictReader(f)}
    rng = np.random.default_rng(20270102)
    data = {s: bootstrap(s, args.scores_root, rows, rng) for s in REPLAY}
    for a, b in (
        ("ESP1-accuracy", "ESP1-accuracy-old"),
        ("ESP1-accuracy", "ESP2-compact"),
        ("ESP1-home", "ESP2-home"),
    ):
        delta = {s: d[a] - d[b] for s, d in data.items() if a in d}
        if "test" in delta:
            delta["mean(test,fresh)"] = (delta["test"] + delta["fresh"]) / 2
        for part, values in delta.items():
            lo, hi = np.percentile(values[1:], [2.5, 97.5])
            print(f"{a} - {b} {part} {values[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
