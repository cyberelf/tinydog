"""Validate a CPU replay timing record."""

from pathlib import Path
import json

RES = Path(__file__).resolve().parent / "results"


def verify_timing(r):
    n = r["samples"]
    if (
        n < 1
        or r["cold_ms"] < 0
        or r["work_fraction"] <= 0
        or not 0 <= r["slower_than_tick"] <= n
    ):
        raise ValueError("clock")
    if not (r["duration_s"] * 10 - 1e-6 <= n < r["duration_s"] * 10 + r["clips"]):
        raise ValueError("duration")
    keys = ["median", "p90", "p95", "p99", "worst"]
    for name in ["latency_ms", "queue_ms", "score_error"]:
        z = [r[name][k] for k in keys]
        if not (min(z) >= 0 and z == sorted(z)):
            raise ValueError("percentile")
    if any(r["queue_ms"][k] + 1e-6 < r["latency_ms"][k] for k in keys):
        raise ValueError("queue")
    if r["score_error"]["p99"] > 0.04 or not 0 <= r["changed"] <= 1 + 0.01 * n:
        raise ValueError("replay")


def verify():
    for p, n in [("valid", 781), ("cal", 1181)]:
        r = json.loads((RES / f"bench109_{p}.json").read_text())
        verify_timing(r)
        if r["samples"] != n or r["clips"] != 12 or r["changed"] != 0:
            raise ValueError("subset")
    print("V109 verified 1962 single-source replay decisions")


if __name__ == "__main__":
    verify()
