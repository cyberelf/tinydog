"""Compare frozen blind votes with panel strata, without publishing any audio."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
VOTES = ROOT / "blind113.csv"
SHA = "957131ed780c5a4fe9158f5fb1fedd13b344010078bc233c29aec1807e5ecaa9"
KEYS = ("correct", "background", "miss", "false_empty")


def tabulate(classes):
    if hashlib.sha256(VOTES.read_bytes()).hexdigest() != SHA:
        raise ValueError("votes changed")
    votes = list(csv.DictReader(VOTES.read_text().splitlines()))
    if [int(r["item"]) for r in votes] != list(range(72)):
        raise ValueError("panel")
    if Counter(classes) != Counter(dict.fromkeys(KEYS, 18)):
        raise ValueError("strata")
    out = {}
    for k in KEYS:
        a = [r for r, tag in zip(votes, classes, strict=True) if tag == k]
        if not all(
            r["sound"] in {"w", "g", "b", "n", "p", "u"}
            and r["confidence"] in {"1", "2"}
            for r in a
        ):
            raise ValueError("codes")
        out[k] = dict(
            all=dict(Counter(r["sound"] for r in a)),
            high=dict(Counter(r["sound"] for r in a if r["confidence"] == "2")),
        )
    return dict(votes=SHA, strata=classes, summary=out)


def compare():
    path = Path("local113/mapping.json")
    proof = json.loads((RES / "panel113.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != proof["digest"]:
        raise ValueError("panel digest")
    items = json.loads(path.read_text())
    for p in ("valid", "cal", "anonymous72"):
        if Counter(r["kind"] for r in items if r["p"] == p) != Counter(
            dict.fromkeys(KEYS, 6)
        ):
            raise ValueError("balance")
    if not all(r["ref"] == (r["kind"] in ["miss", "correct"]) for r in items):
        raise ValueError("annotation")
    result = tabulate([r["kind"] for r in items])
    (RES / "review113.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


def verify():
    result = json.loads((RES / "review113.json").read_text())
    if result != tabulate(result["strata"]):
        raise ValueError("summary")
    if result["summary"]["miss"]["high"] != {"b": 9, "n": 2}:
        raise ValueError("miss")
    print("V113 verified 72 judgments across four strata")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--compare", action="store_true", help="requires the original local panel"
    )
    if p.parse_args().compare:
        compare()
    verify()
