"""Measure proximity to historical annotations only after V72 is sealed."""

import json
from collections import Counter
from pathlib import Path

from count72 import NAMES, check
from count72 import RES as BACK

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
PRIVATE = Path("local78")
CUTS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def bucket(x):
    return next((f"le_{v:g}" for v in CUTS if x <= v + 1e-9), "gt_1")


def collect(rows, events, name):
    a = Counter()
    b = Counter()
    c = Counter()
    for row, ev in zip(rows, events, strict=True):
        if not row["keep"]:
            continue
        for j, (y, h) in enumerate(zip(row["truth"], row[name], strict=True)):
            lo = j * 0.5
            hi = lo + 1
            # Positive duration implies strictly positive intersection with any interval.
            inter = max((min(r, hi) - max(l, lo) for l, r in ev), default=-99.0)
            if (inter > 0) != (y == "1"):
                raise ValueError("reference")
            if y == "0" and h == "1":
                a[bucket(-inter) if ev else "empty"] += 1
                flank = any(
                    row["truth"][i] == "1"
                    for i in [j - 1, j + 1]
                    if 0 <= i < len(row["truth"])
                )
                c["fp_next_to_reference" if flank else "fp_no_positive_neighbor"] += 1
            if y == "1" and h == "0":
                b[bucket(inter)] += 1
                flank = any(
                    row[name][i] == "1"
                    for i in [j - 1, j + 1]
                    if 0 <= i < len(row[name])
                )
                c["fn_next_to_hit" if flank else "fn_no_detected_neighbor"] += 1
    return dict(fp_gap=dict(a), fn_max_overlap=dict(b), neighbors=dict(c))


if __name__ == "__main__":
    check()
    rows = json.loads((BACK / "anonymous72.json").read_text())
    events = json.loads(Path("local72/events.json").read_text())
    stats = json.loads((BACK / "metrics72.json").read_text())["strict"]["models"]
    out = {}
    for k in NAMES[1:]:
        out[k] = collect(rows, events, k)
        assert sum(out[k]["fp_gap"].values()) == stats[k]["fp"]
        assert sum(out[k]["fn_max_overlap"].values()) == stats[k]["fn"]
        print(k, out[k])
    (RES / "boundary78.json").write_text(
        json.dumps(out, sort_keys=True, indent=2) + "\n"
    )
