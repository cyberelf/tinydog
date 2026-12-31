"""Post hoc error analysis by dog-label coverage in the unmodified one-second windows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from stats import CONTROL, VARIANTS, R, cuts, digest, load, read_json, write_json


def coverage(part, folder):
    with (R / "sources.csv").open() as f:
        source = next(
            r for r in csv.DictReader(f) if r["path"].endswith("/" + part + ".tsv")
        )
    labels = Path(source["path"])
    assert digest(labels) == source["sha256"]
    events = defaultdict(list)
    with labels.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            assert row["event_label"] in ("dog", "dog_noise")
            events[row["filename"]].append((float(row["onset"]), float(row["offset"])))
    out = []
    with (R / (part + "_windows.csv")).open() as f:
        for x in csv.DictReader(f):
            begin = int(x["offset"]) / 16000
            end = begin + 1
            # Duration of the union, counting simultaneous labels once.
            covered = 0.0
            prev = begin
            for a, b in sorted(events[Path(x["file"]).name]):
                start = max(prev, a)
                stop = min(b, end)
                if stop > start:
                    covered += stop - start
                    prev = stop
            assert (covered > 0) == bool(int(x["dog"])), x
            out.append(covered)
    np.save(folder / (part + "_duration.npy"), np.array(out))


def report(part, folder):
    variants = (
        VARIANTS
        if part == "valid"
        else ("raw", read_json(folder / "selection.json")["selected"])
    )
    scores, y, _groups, _ = load(part, folder, variants)
    d = np.load(folder / (part + "_duration.npy"))
    np.testing.assert_array_equal(d > 0, y)
    assert np.all(d <= 1 + 1e-9)
    breakdown = {
        "up_to_100ms": y & (d <= 0.10000001),
        "100_to_500ms": (d > 0.10000001) & (d <= 0.50000001),
        "over_500ms": d > 0.50000001,
    }
    result = {}
    for k in CONTROL:
        pred = {v: s[k] >= cuts()[k] for v, s in scores.items()}
        hits = np.stack(list(pred.values()))
        rec = {}
        for b, ix in breakdown.items():
            rec[b] = {
                "n": int(ix.sum()),
                "missed": {v: int((~h & ix).sum()) for v, h in pred.items()},
                "missed_in_all": int((~hits.any(axis=0) & ix).sum()),
            }
        result[k] = {
            "duration": rec,
            "persistent_misses": int((~hits.any(axis=0) & y).sum()),
            "persistent_fp": int((hits.all(axis=0) & ~y).sum()),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--dest", type=Path, default=Path("scores"))
    p.add_argument("parts", nargs="+", choices=["valid", "test"])
    a = p.parse_args()
    for part in a.parts:
        dest = a.dest / (part + "_duration.json")
        if a.check:
            assert report(part, a.dest) == read_json(dest)
        else:
            coverage(part, a.dest)
            write_json(dest, report(part, a.dest))
        print(part, read_json(dest)["v2_context"])
