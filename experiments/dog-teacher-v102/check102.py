"""Independent checks of denominators, overlap, matching and the alarm clock."""

import json
from functools import lru_cache
from itertools import combinations
from math import isclose
from pathlib import Path
from event102 import (
    Alert,
    alarms,
    clipped,
    count_file,
    counts,
    groups,
    pairing,
    summarize,
)
from retrospective102 import pairs


def require(x):
    if not x:
        raise ValueError("check failed")


def exhaustive(left, right, valid):
    @lru_cache(None)
    def seek(i, used):
        if i == len(left):
            return 0
        return max(
            [seek(i + 1, used)]
            + [
                1 + seek(i + 1, used | (1 << j))
                for j, v in enumerate(right)
                if not used & (1 << j) and valid(left[i], v)
            ]
        )

    return seek(0, 0)


def test():
    require(len(groups([(0.0, 0.1), (1.6, 1.7)])) == 2)
    require(len(groups([(0.0, 0.1), (1.599, 1.7)])) == 1)
    require(
        groups([(0.0, 3.0), (0.3, 0.8), (4.4, 4.5)])
        == [[(0.0, 3.0), (0.3, 0.8), (4.4, 4.5)]]
    )
    require(len(alarms([k * 0.1 for k in range(1, 71)], [True] * 70)) == 1)
    for n, expected in [(14, 1), (15, 2), (16, 2)]:
        require(
            len(
                alarms(
                    [k * 0.1 for k in range(1, n + 3)], [True] + [False] * n + [True]
                )
            )
            == expected
        )
    for t, ok, fast in [
        (0.8, 0, 0),
        (1.0, 0, 0),
        (1.5, 1, 1),
        (1.5001, 1, 0),
        (2.0, 1, 0),
        (2.0001, 0, 0),
    ]:
        u = count_file([(1.0, 1.12)], 3.0, [Alert(t, t)])
        require(u["matched"] == ok and u["fast"] == fast)
    require(not pairing([[(0.5, 0.6)]], [Alert(0.4, 0.7)]))
    require(not pairing([[(0.5, 0.6)]], [Alert(1.49, 1.51)]))
    x = count_file(
        [(0.2, 0.3), (0.7, 1.0), (2.5, 2.9)],
        4.0,
        [Alert(0.1, 0.1), Alert(0.55, 0.6), Alert(0.81, 0.92), Alert(3.4, 3.6)],
    )
    y = count_file([], 2.0, [Alert(0.44, 0.44)])
    z = summarize([x, y])
    require(
        (z["metrics"]["tp"], z["metrics"]["fp"], z["metrics"]["fn"], z["within_500ms"])
        == (1, 4, 1, 0.5)
    )
    require(not summarize([count_file([], 3.0, [])])["goals"])
    require(clipped({"samples": 16000, "reference": [[0.8, 1.012]]}) == [(0.8, 1.0)])
    total = 0
    for l in combinations(range(10), 3):
        ref = groups([(x * 0.6, x * 0.6 + 0.21) for x in l])
        for r in combinations(range(8), 3):
            pred = groups([(x * 0.79, x * 0.79 + 0.8) for x in r])

            def positive(a, b):
                return any(y > u and v > x for x, y in a for u, v in b)

            require(pairs(ref, pred) == exhaustive(ref, pred, positive))
            a = [Alert(x * 0.81, x * 0.81 + 0.12) for x in r]

            def timely(e, b):
                return e[0][0] < b.heard and b.sent <= e[0][0] + 1 + 1e-9

            require(len(pairing(ref, a)) == exhaustive(ref, a, timely))
            total += 1
    return total


def check():
    total = test()
    d = json.loads(
        (
            Path(__file__).resolve().parent / "results" / "retrospective102.json"
        ).read_text()
    )
    for p, sizes in [
        ("fresh", (997, 136, 502, 158, 190, 75, 151, 10, 39)),
        ("test", (345, 228, 619, 325, 300, 44, 229, 24, 71)),
    ]:
        a = d[p]["annotations"]
        b = d[p]["merging"]["1.5"]
        c = b["overlap_only"]["v87"]
        require(
            (
                a["files"],
                a["positive_files"],
                a["segments"],
                a["shorter_500ms"],
                b["episodes"],
                b["old_grid_no_complete_output_by_500ms"],
                c["tp"],
                c["fp"],
                c["fn"],
            )
            == sizes
        )
        n = a["segments"]
        for t in (".5", "1.0", "1.5", "2.0", "3.0"):
            r = d[p]["merging"][str(float(t))]
            require(a["positive_files"] <= r["episodes"] <= n)
            n = r["episodes"]
            for field, m in [
                ("overlap_only", n),
                ("file_any_overlap", a["positive_files"]),
            ]:
                for row in r[field].values():
                    require(row["tp"] + row["fn"] == m)
                    require(row == counts(row["tp"], row["tp"] + row["fp"], m))
    print(
        "V102",
        total,
        "paired timing and overlap tests, two partitions and five gaps OK",
    )


if __name__ == "__main__":
    check()
