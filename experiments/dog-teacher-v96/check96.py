"""Audit the frozen blind votes and the file-level comparison offline."""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(ROOT.parent / ("v91" if (ROOT.parent / "v91").exists() else "dog-teacher-v91")),
)
from verify91 import check, load, rows

RES = ROOT / "results"


def verify():
    f = ROOT / "blind96.csv"
    v = load(RES / "controls96.json")
    if hashlib.sha256(f.read_bytes()).hexdigest() != v["answers"]:
        raise ValueError("blind votes")
    with f.open(encoding="utf8") as s:
        votes = list(csv.DictReader(s))
    if [int(a["item"]) for a in votes] != list(range(160)):
        raise ValueError("index")
    count = Counter(a["sound"] + a["confidence"] for a in votes)
    if count != Counter(v["strong"]["by_type"]) + Counter(v["supplement"]["by_type"]):
        raise ValueError("counts")
    for key, n in [("strong", 48), ("supplement", 112)]:
        for cut in ("confident", "all", "voice_only"):
            if sum(v[key][cut].values()) != n:
                raise ValueError("coverage")
    if v["strong"]["confident"] != {"abstained": 21, "tp": 12, "tn": 14, "fp": 1}:
        raise ValueError("control")
    if v["supplement"]["confident"] != {"abstained": 58, "vocal": 43, "other": 11}:
        raise ValueError("weak clips")
    r = load(RES / "effect96.json")
    if len(r["files"]) != 18 or rows("valid", r["rules"]) != 73:
        raise ValueError("coverage")
    for d in r["files"].values():
        check(d["metrics"], 200, 115)
    print("V96 blind counts, 18 file and 73 window comparisons verified")


if __name__ == "__main__":
    verify()
