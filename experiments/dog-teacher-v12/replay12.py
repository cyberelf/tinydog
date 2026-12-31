"""Recompute all window and recording counts with the standard library only."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
sys.path.insert(1, str(ROOT.parent / "dog-teacher-v11"))
from replay11 import HEADER, SUPPORT, aggregate, sha, show
from replay11 import R as HIST


def compare(name):
    with (
        (HIST / (name + ".csv")).open() as original,
        (R / (name + ".csv")).open() as new,
    ):
        old = csv.DictReader(original)
        latest = csv.DictReader(new)
        shared = HEADER + ["room11", "vocal11", "unified11"]
        for a, b in zip(old, latest, strict=True):
            if any(a[k] != b[k] for k in shared):
                raise ValueError("historical row or decision mismatch")


def summary():
    for k in ("fresh", "test"):
        compare(k)
    out = {}
    for p, expected in SUPPORT.items():
        subset = p == "no_known_overlap"
        name = "fresh" if subset else p
        item = aggregate(R / (name + ".csv"), subset)
        support = tuple(
            item[k] for k in ("recordings", "sources", "windows", "positive")
        )
        if support != expected:
            raise ValueError((p, support, expected))
        out[p] = item
    return out


def verify_inputs():
    info = json.loads((ROOT / "frozen.json").read_text())
    for name, h in info["hashes"].items():
        version, rel = name.split("/", 1)
        folder = ROOT if version == "v12" else ROOT.parent / ("dog-teacher-" + version)
        path = folder / rel
        if not path.is_file() and not (
            rel.endswith(".py") or rel.startswith("results/")
        ):
            continue
        if not path.is_file() or sha(path) != h:
            raise ValueError("missing or changed source or model: " + name)
    for name, h in info["assets"].items():
        asset = ROOT / "assets" / name
        if asset.is_file() and sha(asset) != h:
            raise ValueError("invalid pretrained asset: " + name)


def check():
    sealed = json.loads((R / "sealed.json").read_text())
    if sealed["lock"] != sha(ROOT / "frozen.json"):
        raise ValueError("lock mismatch")
    info = json.loads((R / "checksums.json").read_text())
    for name, h in info.items():
        if sha(R / name) != h:
            raise ValueError("result mismatch: " + name)
    z = summary()
    if z != json.loads((R / "metrics.json").read_text()):
        raise ValueError("counts differ")
    return z


if __name__ == "__main__":
    verify_inputs()
    show(check())
