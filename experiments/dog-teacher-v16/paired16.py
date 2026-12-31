"""Replay versioned predictions relative to the V14 anonymous, development-only rows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
BASE = FOLDER.parent / "dog-teacher-v14"
if not BASE.is_dir():
    BASE = FOLDER.parent / "v14"
sys.path.insert(0, str(BASE))
from replay14 import require, metric, compare


def rows(part):
    path = BASE / "results" / (part + "_fold14.csv")
    with path.open() as f:
        reader = csv.DictReader(f)
        data = list(reader)
    return (
        [int(r["actual"]) for r in data],
        [int(r["decision"]) for r in data],
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def flips(y, prior, after):
    return dict(
        fixed_fp=sum(
            a and not b and not t for t, a, b in zip(y, prior, after, strict=True)
        ),
        fixed_fn=sum(
            (not a and b and bool(t)) for t, a, b in zip(y, prior, after, strict=True)
        ),
        incorrect_fp=sum(
            not a and b and not t for t, a, b in zip(y, prior, after, strict=True)
        ),
        incorrect_fn=sum(
            (a and not b and bool(t)) for t, a, b in zip(y, prior, after, strict=True)
        ),
    )


def delta(y, prior, after):
    return [
        i for i, (a, b) in enumerate(zip(prior, after, strict=True)) if int(a) != int(b)
    ]


def check(folder):
    out = json.loads((folder / "results/paired.json").read_text())
    require(len(out) > 0, "no results")
    for part, bank in out.items():
        y, prior, digest = rows(part)
        require(bank["rows"] == len(y) and bank["sha256"] == digest, "source")
        for name, data in bank["changes"].items():
            diff = data["flip"]
            require(
                sorted(set(diff)) == diff and all(0 <= i < len(y) for i in diff),
                "indices",
            )
            after = prior.copy()
            for i in diff:
                after[i] = 1 - after[i]
            require(flips(y, prior, after) == data["change"], name)
            ref = data["source"]
            file = folder / "results" / (ref[0] + ".json")
            expected = json.loads(file.read_text())
            for k in ref[1:]:
                expected = expected[k]
            compare(metric(y, after), expected, folder.name + " " + part + " " + name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path, nargs="?", default=FOLDER)
    check(ap.parse_args().directory)
