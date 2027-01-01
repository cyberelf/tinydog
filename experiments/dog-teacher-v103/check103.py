"""Verify aggregate streaming alarm counts using the standard library only."""

from pathlib import Path
from math import isfinite, isclose
import sys
import json

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(
    0,
    str(
        ROOT.parent
        / ("v102" if (ROOT.parent / "v102").exists() else "dog-teacher-v102")
    ),
)
from event102 import counts

POSITIVES = {"valid": 149, "cal": 112, "anonymous72": 127}


def load(path):
    return json.loads(path.read_text())


def check(row, n):
    a, b, k = row["matched"], row["alarms"], row["fast"]
    if not (
        0 <= k <= a <= min(b, n)
        and row["episodes"] == n
        and row["metrics"] == counts(a, b, n)
    ):
        raise ValueError("denominator")
    if not isclose(row["within_500ms"], k / n) or row["goals"] != (
        row["metrics"]["passed"] and k * 10 >= 9 * n
    ):
        raise ValueError("timeliness")
    if row["empty_alarms"] + row["unmatched_in_positive"] != b - a:
        raise ValueError("alarm accounting")
    if not isclose(
        row["empty_alerts_per_hour"], row["empty_alarms"] * 3600 / row["empty_seconds"]
    ):
        raise ValueError("exposure")
    med = row["median_matched_ms"]
    if (not a and med is not None) or (a and not (0 < med <= 1000.000001)):
        raise ValueError("median")


def verify_bank(items, p):
    n = POSITIVES[p]
    for r in items.values():
        if len(r["cuts"]) != 5 or not all(map(isfinite, [*r["cuts"], r["full_cut"]])):
            raise ValueError("calibration")
        for row in (r, r["no_flush"], r["plus_50ms"]):
            check(row, n)
        slower = r["plus_50ms"]
        if (
            slower["alarms"] != r["alarms"]
            or slower["fast"] > r["fast"]
            or slower["matched"] > r["matched"]
        ):
            raise ValueError("compute time")
        end = r["no_flush"]
        if (
            end["alarms"] > r["alarms"]
            or end["matched"] > r["matched"]
            or end["fast"] > r["fast"]
        ):
            raise ValueError("partial tick")
    return len(items)


def verify():
    probe = load(RES / "causality103_mps.json")
    if (
        probe["prefixes"] != 51
        or probe["earlier"] + probe["future"] != 51
        or not 0 <= probe["worst"] <= 0.00001
    ):
        raise ValueError("causality")
    total = 0
    for p in POSITIVES:
        a = load(RES / f"basic103_{p}.json")
        if set(a) != {"dog", "voice", "confirmed", "contrast"}:
            raise ValueError("candidates")
        total += verify_bank(a, p)
    print("V103 verified", total, "causal baselines and timing controls")


if __name__ == "__main__":
    verify()
