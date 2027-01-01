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


def verify():
    total = 0
    names = {"standard_" + str(g) for g in (0.4, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0)}
    names |= {
        p + "_" + str(g)
        for p in ("strong", "active", "extend", "agree", "rising")
        for g in (0.7, 1.0, 1.2, 1.5)
    }
    for f in RES.glob("*.json"):
        tag, p = f.stem.rsplit("_", 1)
        base = load(version(104) / "results" / f.name)
        for k, b in load(f).items():
            if set(b) != names:
                raise ValueError("policies")
            expected = base[k + "_start"]
            if not all(expected[name] == v for name, v in b["standard_1.5"].items()):
                raise ValueError("control")
            for row in b.values():
                check(row, POSITIVES[p])
            a = [
                b["standard_" + str(g)]["alarms"]
                for g in (0.4, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0)
            ]
            if sorted(a, reverse=True) != a:
                raise ValueError("rearm")
            total += len(b)
    if total != 168:
        raise ValueError("reports")
    print("V107 verified", total, "notification policies")


if __name__ == "__main__":
    verify()
