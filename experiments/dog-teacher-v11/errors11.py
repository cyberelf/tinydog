"""Post-evaluation diagnostic only. Never used by training, selection or inference."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from replay11 import ROOT, R


def analyze(part, local):
    with (R / (part + ".csv")).open() as f:
        src = list(csv.DictReader(f))
    group = defaultdict(list)
    for row in src:
        group[int(row["recording"])].append(row)
    items = json.loads((local / (part + ".json")).read_text())
    current = "room11" if part == "fresh" else "vocal11"
    previous = "joint9" if part == "fresh" else "confirmed10"
    counts = Counter()
    fpc = Counter()
    fnc = Counter()
    details = []
    for i, rows in group.items():
        d = items[i]
        assert d["idx"] == i
        ref = d["reference"]
        y, z, q = [
            np.array([bool(int(r[k])) for r in rows])
            for k in ["truth", current, previous]
        ]
        fp = z & ~y
        fn = y & ~z
        assert len(y) > 0
        for j in np.flatnonzero(fp):
            gap = min(
                [max(0, a - j * 0.5 - 1, j * 0.5 - b) for a, b in ref], default=999.0
            )
            k = (
                "no_reference"
                if not ref
                else "adjacent_100ms"
                if gap <= 0.1000001
                else "adjacent_250ms"
                if gap <= 0.2500001
                else "adjacent_500ms"
                if gap <= 0.5000001
                else "farther"
            )
            fpc[k] += 1
        for j in np.flatnonzero(fn):
            cov = sum(max(0, min(j * 0.5 + 1, b) - max(j * 0.5, a)) for a, b in ref)
            k = (
                "no_alert"
                if not z.any()
                else "up_to_100ms"
                if cov <= 0.1000001
                else "up_to_250ms"
                if cov <= 0.2500001
                else "up_to_500ms"
                if cov <= 0.5000001
                else "longer"
            )
            fnc[k] += 1
        for k, v in [
            ("both_false_alarm", q & fp),
            ("both_miss", ~q & fn),
            ("new_alarm", ~q & fp),
            ("new_miss", q & fn),
            ("avoided_alarm", ~z & q & ~y),
            ("recovered", z & ~q & y),
        ]:
            counts[k] += int(v.sum())
        if fp.any() or fn.any():
            details.append(
                (
                    i,
                    int(y.sum()),
                    int(z.sum()),
                    int(fp.sum()),
                    int(fn.sum()),
                    int((q != y).sum()),
                )
            )
    print(part, counts, fpc, fnc)
    print("top counts, recording / truth / prediction / FP / FN / prior errors")
    for k in (3, 4):
        print(sorted(details, key=lambda x: x[k], reverse=True)[:17])
    for flag in [False, True]:
        group = [r[3] for r in details if bool(r[1]) == flag and r[3]]
        print(
            "positive file",
            flag,
            "files",
            len(group),
            "windows",
            sum(group),
            "worst 5",
            sum(sorted(group)[-5:]),
        )
    return dict(
        current=current,
        previous=previous,
        changes=counts,
        false_alarms=fpc,
        misses=fnc,
        recordings_with_error=len(details),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", type=Path, default=ROOT.parent / "dog-teacher-v10/local")
    a = p.parse_args()
    (R / "errors.json").write_text(
        json.dumps({k: analyze(k, a.local) for k in ["fresh", "test"]}, indent=2) + "\n"
    )
