"""Use the anonymous prediction deltas to separate global and local errors.
The union of detections is a diagnostic, not a label-based decision rule.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
VERSIONS = (28, 30, 34, 35, 36, 37, 41)


def version(v):
    a = ROOT.parent / ("dog-teacher-v" + str(v))
    return (a if a.is_dir() else ROOT.parent / ("v" + str(v))) / "results"


def predictions(p):
    path = version(14) / (p + "_fold14.csv")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    y = []
    pred = []
    groups = []
    with path.open() as f:
        for row in csv.DictReader(f):
            j = int(row["recording"])
            if j == len(groups):
                groups.append([])
            if j != len(groups) - 1 or int(row["step"]) != len(groups[j]):
                raise ValueError("recording grid")
            groups[j].append(len(y))
            y.append(bool(int(row["actual"])))
            pred.append(bool(int(row["decision"])))
    variants = {}
    for v in VERSIONS:
        raw = json.loads((version(v) / "paired.json").read_text())[p]
        if raw["sha256"] != digest or raw["rows"] != len(y):
            raise ValueError("different windows")
        for k, d in raw["changes"].items():
            z = pred.copy()
            for i in d["flip"]:
                z[i] = not z[i]
            variants[str(v) + "_" + k] = z
    anchor = variants["28_reference"]
    for k in ("30_anchor", "34_anchor", "35_anchor", "36_anchor", "41_guard_anchor"):
        if variants[k] != anchor:
            raise ValueError(("reference", k))
    return y, groups, anchor, variants


def segments(y, g, z):
    out = []
    for ids in g:
        n = sum(y[i] for i in ids)
        detections = sum(z[i] for i in ids)
        good = sum(y[i] and z[i] for i in ids)
        if n == 0:
            role = "empty" if detections else "silent"
        elif good == 0:
            role = "missed" if detections == 0 else "wrong_time"
        elif n > good:
            role = "partial"
        elif detections > good:
            role = "excess"
        else:
            role = "perfect"
        out.append((role, good, detections - good, n - good))
    return out


def summary(rows):
    return {
        "files": len(rows),
        "tp": sum(v[1] for v in rows),
        "fp": sum(v[2] for v in rows),
        "fn": sum(v[3] for v in rows),
    }


def run(p):
    y, g, z, variants = predictions(p)
    rows = segments(y, g, z)
    groups = {}
    for role in (
        "missed",
        "wrong_time",
        "partial",
        "excess",
        "perfect",
        "empty",
        "silent",
    ):
        keep = [j for j, r in enumerate(rows) if r[0] == role]
        groups[role] = summary([rows[j] for j in keep])
    base = summary(rows)
    if sum(q["files"] for q in groups.values()) != len(g):
        raise ValueError("categories")
    if sum(y) != base["tp"] + base["fn"]:
        raise ValueError("reference")
    detail = {}
    missed = {j for j, r in enumerate(rows) if r[0] in ("missed", "wrong_time")}
    fixed = set()
    for key, v in variants.items():
        tab = segments(y, g, v)
        recovered = [j for j in missed if tab[j][1] > 0]
        fixed.update(recovered)
        detail[key] = {
            **summary(tab),
            "recovered": len(recovered),
            "recovered_windows": sum(tab[j][1] for j in recovered),
            "lost": sum(r[1] > 0 and u[1] == 0 for r, u in zip(rows, tab, strict=True)),
            "false_files": sum(r[0] == "empty" for r in tab),
            "false_windows": sum(r[2] for r in tab if r[0] == "empty"),
            "missed": sum(r[0] in ("missed", "wrong_time") for r in tab),
        }
    union = [any(v[i] for v in variants.values()) for i in range(len(y))]
    panel = segments(y, g, union)
    other = {j for j, r in enumerate(panel) if r[0] in ("missed", "wrong_time")}
    if other != missed - fixed:
        raise ValueError("recovery")
    return {
        "baseline": base,
        "partition": groups,
        "comparison": detail,
        "union": summary(panel),
        "files_without_overlap_after_union": len(other),
        "positive_windows_on_these_files": sum(rows[j][3] for j in other),
        "unique_votes": len({bytes(v) for v in variants.values()}),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for p in ("valid", "cal"):
        d = run(p)
        print(
            p,
            d["baseline"],
            d["partition"],
            d["union"],
            d["files_without_overlap_after_union"],
            d["unique_votes"],
        )
        f = RES / (p + "_diagnosis42.json")
        if a.write:
            f.write_text(json.dumps(d, indent=2) + "\n")
        if json.loads(f.read_text()) != d:
            raise ValueError("archive")
