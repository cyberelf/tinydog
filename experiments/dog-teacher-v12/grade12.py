"""Verify the prediction lock, then join to historical labels. Never called by training."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audio4 import digest
from baselines import names
from cache11 import CACHE, index
from grade11 import paired
from learning import save
from replay12 import HEADER, HIST, R, show, summary
from seal12 import FROZEN, SPLITS, keys
from targets import wins


def grade(p, manifest, v6, v10):
    expected = manifest["predictions"][p]
    file = CACHE / p / "frozen12.npz"
    if digest(file) != expected:
        raise ValueError("predictions changed")
    with np.load(file) as arr:
        assert arr["lock"].item() == manifest["lock"]
        assert np.array_equal(keys(p), arr["keys"])
        assert set(arr.files) == set(SPLITS[p]) | {"lock", "keys"}
        z = {k: arr[k] for k in SPLITS[p]}
    with (HIST / (p + ".csv")).open() as f:
        ref = list(csv.DictReader(f))
    files = index(p)["files"]
    y = np.load(v6 / "results" / (p + "_truth.npz"))["y"].reshape(-1).astype(bool)
    source = np.array([int(row["source"]) for row in ref])
    with np.load(v6 / "results" / (p + "_scores.npz")) as old:
        assert np.array_equal(old["paths"], names(p))
        offsets = old["offsets"]
        groups = old["groups"]
    assert len(y) == len(ref) and all(
        x.shape == y.shape and np.isfinite(x).all() for x in z.values()
    )
    previous, current = ("room11", "room12") if p == "fresh" else ("vocal11", "vocal12")
    local = json.loads((v10 / "local" / (p + ".json")).read_text())
    data = []
    audit = {"fp": Counter(), "fn": Counter(), "changes": Counter()}
    errors = []
    ids = {}
    pos = 0
    for i, ((name, n, _, _), d) in enumerate(zip(files, local, strict=True)):
        assert i == d["idx"] and n == d["samples"]
        truth = wins(d["reference"], n)
        sl = slice(pos, pos + len(truth))
        assert np.array_equal(offsets[sl], np.arange(len(truth)) * 8000)
        assert np.array_equal(truth, y[sl]) and len(set(groups[sl])) == 1
        g = ids.setdefault(groups[pos], len(ids))
        assert np.all(source[sl] == g)
        new = z[current][sl] >= 0
        old = np.array([int(k[previous]) for k in ref[sl]], bool)
        fp = new & ~truth
        fn = ~new & truth
        changes = audit["changes"]
        for mask, key in [
            (fp & ~old, "new_fp"),
            (fn & old, "new_fn"),
            (~new & old & ~truth, "removed_fp"),
            (new & ~old & truth, "recovered_fn"),
        ]:
            changes[key] += int(mask.sum())
        for j in np.flatnonzero(fp):
            gap = min(
                [max(0, a - j * 0.5 - 1, j * 0.5 - b) for a, b in d["reference"]],
                default=999.0,
            )
            key = (
                "no_reference"
                if not d["reference"]
                else "within_100ms"
                if gap <= 0.1000001
                else "within_500ms"
                if gap <= 0.5000001
                else "far"
            )
            audit["fp"][key] += 1
        for j in np.flatnonzero(fn):
            overlap = sum(
                max(0, min(b, j * 0.5 + 1) - max(a, j * 0.5)) for a, b in d["reference"]
            )
            key = (
                "no_alert"
                if not new.any()
                else "up_to_100ms"
                if overlap <= 0.1000001
                else "up_to_250ms"
                if overlap <= 0.2500001
                else "long"
            )
            audit["fn"][key] += 1
        if fp.any() or fn.any():
            errors.append(
                dict(
                    recording=i,
                    fp=int(fp.sum()),
                    fn=int(fn.sum()),
                    empty=not bool(truth.any()),
                    silent=not bool(new.any()),
                )
            )
        for j, row in enumerate(ref[sl]):
            cols = [int(row[k]) for k in HEADER]
            assert cols[:3] == [i, g, j] and cols[-1] == int(truth[j])
            data.append(
                cols
                + [int(row[k]) for k in ("room11", "vocal11", "unified11")]
                + [int(q[pos + j] >= 0) for q in z.values()]
            )
        pos += len(truth)
    assert pos == len(y)
    out = R / (p + ".csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*HEADER, "room11", "vocal11", "unified11", *z])
        w.writerows(data)
    audit.update(
        affected=len(errors),
        missed_files=sum(int(e["silent"]) for e in errors),
        spurious_files=sum(int(e["empty"]) for e in errors),
        worst=sorted(errors, key=lambda d: -d["fp"] - d["fn"])[:24],
    )
    return audit


def main(v6, v10):
    manifest = json.loads((R / "sealed.json").read_text())
    if digest(FROZEN) != manifest["lock"] or set(manifest["predictions"]) != set(
        SPLITS
    ):
        raise ValueError("lock mismatch or missing outputs")
    audit = {p: grade(p, manifest, v6, v10) for p in SPLITS}
    scores = summary()
    ci = {
        k: paired(
            R / (("test" if k == "test" else "fresh") + ".csv"),
            "vocal11" if k == "test" else "room11",
            "vocal12" if k == "test" else "room12",
            k == "no_known_overlap",
        )
        for k in scores
    }
    for obj, name in ((scores, "metrics"), (ci, "paired"), (audit, "errors")):
        save(obj, R / (name + ".json"))
    save(
        {
            k: digest(R / k)
            for k in (
                "fresh.csv",
                "test.csv",
                "metrics.json",
                "paired.json",
                "errors.json",
                "sealed.json",
            )
        },
        R / "checksums.json",
    )
    show(scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", type=Path, required=True)
    ap.add_argument("--v10", type=Path, required=True)
    args = ap.parse_args()
    main(args.v6, args.v10)
