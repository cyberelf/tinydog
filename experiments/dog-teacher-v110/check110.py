"""Audit aggregate results and timing invariants using Python's standard library."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def version(v):
    return ROOT.parent / (
        f"v{v}" if (ROOT.parent / f"v{v}").is_dir() else f"dog-teacher-v{v}"
    )


sys.path.insert(0, str(version(103)))
from check103 import load, check, POSITIVES

sys.path.insert(0, str(version(109)))
from check109 import verify_timing


def verify():
    proof = load(RES / "proof110.json")
    for k in ["voice", "room"]:
        r = proof[k]
        if (
            r["cold_lengths"] != 15
            or not 0 <= r["head_max"] <= 0.0002
            or not 0 <= r["feature_max"] <= 0.04
        ):
            raise ValueError("export")
    total = 0
    for p, n in [("valid", 200), ("cal", 587), ("anonymous72", 666)]:
        if p != "valid" and not (RES / f"bench110_{p}.json").exists():
            continue
        r = load(RES / f"bench110_{p}.json")
        verify_timing(r)
        if r["part"] != p or r["clips"] != n:
            raise ValueError("coverage")
        a, b = r["audio_time"], r["with_queue"]
        for q in [a, b]:
            check(q, POSITIVES[p])
        if (
            a["alarms"] != b["alarms"]
            or b["matched"] > a["matched"]
            or b["fast"] > a["fast"]
        ):
            raise ValueError("inference")
        tag = "first104" if p == "valid" else "firsthome104"
        ref = load(version(104) / "results" / f"{tag}_{p}.json")[
            r["mode"] + "_early_start"
        ]
        if r["cuts"] != ref["cuts"]:
            raise ValueError("calibration")
        if r["changed"] == 0 and any(
            ref[k] != a[k] for k in ["metrics", "fast", "alarms"]
        ):
            raise ValueError("predictions")
        total += r["samples"]
    print("V110 verified conversion and", total, "streaming steps")


if __name__ == "__main__":
    verify()
