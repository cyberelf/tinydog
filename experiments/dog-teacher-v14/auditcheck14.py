"""Verify the published exclusion counts, pairs, cluster sizes and masks offline."""

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def read(k):
    return json.loads((RES / (k + ".json")).read_text())


def check(v, msg):
    if not v:
        raise ValueError(msg)


def audit():
    extra = read("clean14")
    core = read("separate14")
    for key in (
        "pilot14",
        "vocal_duplicates14",
        "eval_duplicates14",
        "internal_duplicates14",
        "dev_duplicates14",
        "new_duplicates14",
        "calibration_duplicates14",
    ):
        r = read(key)
        check(
            r["descriptor"]
            == (0.81 if key in ("pilot14", "vocal_duplicates14") else 0.92),
            key,
        )
        check(r["window_s"] == 0.8 and r["high"] == 0.90 and r["possible"] == 0.76, key)
        check(
            sum(o["possible"] for o in r["overlaps"])
            == r["pairs"]
            <= r["candidate_offsets"],
            key,
        )
        if key == "vocal_duplicates14":
            check(r["pairs"] == 0, key)
            continue
        s = read("support_" + key)
        check(sum(o["total_pairs"] for o in s) == r["pairs"], key)
        for o in s:
            check(
                o["wide_pairs"] <= o["total_pairs"]
                and o["wide_pairs"] == sum(o["source_counts"].values()),
                key,
            )
            check(
                o["wide_right"] <= o["wide_pairs"]
                and o["wide_left"] <= o["wide_pairs"],
                key,
            )
    for data in (core, extra):
        for p, n in data["files"].items():
            check(
                p not in ("external", "fresh", "public", "test"), "evaluation exclusion"
            )
            for tag in ("strict", "exclude"):
                rows = data[tag][p]
                check(rows == sorted(set(rows)) and all(0 <= i < n for i in rows), p)
                check(
                    len(rows)
                    == data["summary"]["excluded" if tag == "exclude" else "strict"][p],
                    p,
                )
                if p in core["files"]:
                    check(rows == core[tag][p], p)
            check(set(data["exclude"][p]) <= set(data["strict"][p]), p)
        size = sorted(map(len, data["supplement_clusters"]), reverse=True)
        check(
            size == [12] + [2] * 6
            and size == data["summary"]["supplement_cluster_sizes"],
            "auxiliary groups",
        )
        ids = [i for g in data["supplement_clusters"] for i in g]
        check(
            len(set(ids)) == len(ids) == 24
            and min(ids) >= 0
            and max(ids) < data["files"]["supplement"],
            "duplicate index",
        )
    groups = read("fold_groups14")["pairs"]
    seen = set()
    for g in groups:
        for p, i in g:
            check(
                p in ("cal", "weak")
                and 0 <= i < core["files"][p]
                and i not in core["exclude"][p]
                and (p, i) not in seen,
                p,
            )
            seen.add((p, i))
    check(len(groups) == 4 and len(seen) == 8, "fold grouping")
    a = core["summary"]["excluded"]
    train = sum(
        a[k] for k in ("strong", "room", "animal", "extra", "supplement", "background")
    )
    dev = sum(a.values()) - train
    check((train, dev) == (70, 18), "base counts")
    check(extra["summary"]["excluded"]["synthetic"] == 0, "synthetic")
    check(extra["summary"]["excluded"]["domestic"] == 19, "weak extra")
    return train, dev, len(groups)


if __name__ == "__main__":
    print(
        "V14 exclusion audit OK, previous training / development / linked groups",
        *audit(),
    )
