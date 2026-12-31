"""Only run once BOTH sets of decisions have been sealed. Retain anonymous counts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from baselines import names
from cache11 import CACHE, index
from replay11 import HEADER, ROOT, R, sha, summary, verify
from targets import wins


def save(v, f):
    (R / f).write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def grade(part, args, manifest):
    import hashlib

    old = args.v8 / "results"
    with (old / f"{part}.csv").open() as fd:
        rows = list(csv.DictReader(fd))
    excl = (
        set(json.loads((old / "excluded_recordings.json").read_text()))
        if part == "fresh"
        else set()
    )
    # V8 CSV stores only the earlier overlap list. Use the later union in review8.
    prior = (
        set(
            json.loads((args.v6 / "results" / "known_overlap.json").read_text())[
                "shared_video_ids"
            ]["fresh"]
        )
        if part == "fresh"
        else set()
    )
    assert {int(row["recording"]) for row in rows if int(row["known_overlap"])} <= excl
    detailed = json.loads((args.v10 / "local" / f"{part}.json").read_text())
    historical = json.loads((args.v10 / "results" / "metrics.json").read_text())[part]
    y = np.load(args.v6 / "results" / f"{part}_truth.npz")["y"].reshape(-1).astype(bool)
    with np.load(args.v6 / "results" / f"{part}_scores.npz") as oldpred:
        ordered = oldpred["paths"]
        sources = oldpred["groups"]
        offsets = oldpred["offsets"]
    records = index(part)["files"]
    keys = [hashlib.sha256(x[0].encode()).hexdigest() for x in records]
    assert len(rows) == len(y) == len(ordered) and np.array_equal(names(part), ordered)
    with np.load(CACHE / part / "frozen11.npz") as z:
        assert z["lock"].item() == manifest["lock"] and np.array_equal(z["keys"], keys)
        scores = {k: z[k] for k in z.files if k not in ("lock", "keys")}
    assert all(a.shape == y.shape and np.isfinite(a).all() for a in scores.values())
    decoded = {k: (v >= 0).astype(int) for k, v in scores.items()}
    groups = {}
    out = []
    i = 0
    for r, ((name, n, *_), d) in enumerate(zip(records, detailed, strict=True)):
        assert r == d["idx"] and n == d["samples"]
        truth = wins(d["reference"], n)
        v10 = wins(d["predictions"]["confirmed"], n)
        sl = slice(i, i + len(truth))
        assert (ordered[sl] == name).all() and np.array_equal(
            offsets[sl], 8000 * np.arange(len(truth))
        )
        assert np.array_equal(y[sl], truth) and len(set(sources[sl])) == 1
        for j, row in enumerate(rows[sl]):
            col = [int(row[k]) for k in HEADER]
            s = groups.setdefault(sources[i], col[1])
            assert col == [r, s, j, int(name[1:12] in prior), int(truth[j])]
            col[3] = int(r in excl)
            out.append(
                [
                    *col,
                    int(row["vocal8"]),
                    int(row["joint9"]),
                    int(v10[j]),
                    *[z[i + j] for z in decoded.values()],
                ]
            )
        i += len(truth)
    assert len(set(groups.values())) == len(groups) and len(y) == len(out) == i
    with (R / f"{part}.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*HEADER, "vocal8", "joint9", "confirmed10", *decoded])
        w.writerows(out)
    return historical["confirmed"]["windows"]


def paired(path, prior, current, filtered=False):
    with path.open() as f:
        items = [
            row
            for row in csv.DictReader(f)
            if not filtered or row["known_overlap"] == "0"
        ]
    group = np.unique([int(r["source"]) for r in items], return_inverse=True)[1]
    y = np.array([int(row["truth"]) for row in items])
    n = int(group.max() + 1)
    rng = np.random.default_rng(1107)
    w = rng.multinomial(n, np.ones(n) / n, size=4000).astype(float)

    def evaluate(k):
        z = np.array([int(row[k]) for row in items])
        tp, found, gold = (w @ np.bincount(group, weights=a) for a in [y * z, z, y])
        return np.column_stack(
            [
                tp / np.maximum(1, found),
                tp / np.maximum(1, gold),
                2 * tp / np.maximum(1, found + gold),
            ]
        )

    a, b = evaluate(prior), evaluate(current)

    def bounds(x):
        return dict(
            zip(
                ["precision", "recall", "f1"],
                np.quantile(x, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )

    return dict(
        previous=prior,
        current=current,
        sources=n,
        replicates=len(a),
        current_ci95=bounds(b),
        change_ci95=bounds(b - a),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in [6, 8, 10]:
        p.add_argument(
            "--v" + str(n), type=Path, default=ROOT.parent / f"dog-teacher-v{n}"
        )
    args = p.parse_args()
    manifest = json.loads((R / "sealed.json").read_text())
    assert sha(ROOT / "frozen.json") == manifest["lock"]
    assert manifest["predictions"] == {
        k: sha(CACHE / k / "frozen11.npz") for k in ["fresh", "test"]
    }
    history = {k: grade(k, args, manifest) for k in manifest["predictions"]}
    metrics = summary()
    for k, m in history.items():
        assert metrics[k]["metrics"]["confirmed10"]["windows"] == m
    ci = {
        k: paired(
            R / ("test.csv" if k == "test" else "fresh.csv"),
            "confirmed10" if k == "test" else "joint9",
            "vocal11" if k == "test" else "room11",
            k == "no_known_overlap",
        )
        for k in metrics
    }
    save(ci, "paired.json")
    save(metrics, "metrics.json")
    save(
        {
            k: sha(R / k)
            for k in [
                "fresh.csv",
                "test.csv",
                "paired.json",
                "metrics.json",
                "sealed.json",
            ]
        },
        "digest.json",
    )
    verify()
