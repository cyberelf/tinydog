"""Audit aggregate results and timing invariants using Python's standard library."""

from pathlib import Path
import sys
from math import isfinite

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def version(v):
    return ROOT.parent / (
        f"v{v}" if (ROOT.parent / f"v{v}").is_dir() else f"dog-teacher-v{v}"
    )


sys.path.insert(0, str(version(103)))
from check103 import load, verify_bank, POSITIVES


def verify_train(x, n):
    if (
        x["training"] != n
        or x["epochs"] != 15
        or len(x["history"]) != 15
        or not all(isfinite(a) and a > 0 for a in x["history"])
    ):
        raise ValueError("training")
    if len(x["causality"]) != 3 or not all(0 <= v <= 0.0001 for v in x["causality"]):
        raise ValueError("prefixes")


def verify():
    total = 0
    for domain, target in [("voice", dict(strong=1268)), ("room", dict(room=856))]:
        for style in ["full", "early", "focus", "frame"]:
            for seed in [10403, 10427]:
                r = load(RES / f"{domain}_{style}_{seed}.json")
                verify_train(r, target)
                if (
                    r["parameters"] != (127766 if style == "frame" else 263366)
                    or r["style"] != style
                    or r["seed"] != seed
                ):
                    raise ValueError("architecture")
    for p in POSITIVES:
        k = "voice" if p == "valid" else "room"
        first = "first104" if p == "valid" else "firsthome104"
        a = load(RES / f"{first}_{p}.json")
        b = load(RES / f"{k}104_{p}.json")
        if not (
            len(a) == 8
            and len(b) == 40
            and all(b.get(name) == val for name, val in a.items())
        ):
            raise ValueError("reference")
        for x in [a, b]:
            total += verify_bank(x, p)
    print("V104 verified 16 training runs and", total, "timed evaluations")


if __name__ == "__main__":
    verify()
