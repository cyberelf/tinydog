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
from check103 import load, POSITIVES
from event102 import counts


def verify():
    total = 0
    for f in RES.glob("*.json"):
        tag, p = f.stem.rsplit("_", 1)
        base = {"basic103": 103, "basic105": 105}.get(tag, 104)
        ref = load(version(base) / "results" / f.name)
        rows = load(f)
        if set(ref) != set(rows):
            raise ValueError("detectors")
        for name, r in rows.items():
            main = ref[name]
            n = POSITIVES[p]
            a = main["alarms"]
            last = -1
            for ms in [100, 200, 300, 400, 500, 600, 750, 1000, 1500, 2000, 3000]:
                m = r["curve"][str(ms)]
                if m != counts(m["tp"], a, n) or m["tp"] < last:
                    raise ValueError("paired counts")
                last = m["tp"]
            if (
                main["metrics"] != r["curve"]["1000"]
                or main["fast"] != r["curve"]["500"]["tp"]
            ):
                raise ValueError("deadline")
            if (
                sum(r["false"].values()) != main["metrics"]["fp"]
                or sum(r["missed"].values()) != main["metrics"]["fn"]
            ):
                raise ValueError("unmatched")
            if not 0 <= r["late_after_end"] <= last - main["matched"]:
                raise ValueError("late")
            s = r["starts"]
            for k, v in [("", n), ("_hit", main["matched"]), ("_fast", main["fast"])]:
                if sum(s.get(j + k, 0) for j in ["first_half_second", "other"]) != v:
                    raise ValueError("starts")
            total += 1
    if total < 162:
        raise ValueError("reports")
    print("V106 verified", total, "alarm lists at 11 deadlines")


if __name__ == "__main__":
    verify()
