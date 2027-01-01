"""Recount connected errors from the stored V68 baseline. No original audio is needed."""

import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def folder(i):
    return next(
        p
        for p in (ROOT.parent / f"dog-teacher-v{i}", ROOT.parent / f"v{i}")
        if p.is_dir()
    )


def errors(p):
    f = folder(14) / "results" / (p + "_fold14.csv")
    with f.open() as src:
        rows = list(csv.DictReader(src))
    y = [int(r["actual"]) for r in rows]
    g = [int(r["recording"]) for r in rows]
    b = [int(r["decision"]) for r in rows]
    flips = json.loads((folder(73) / "results/paired.json").read_text())[p]["changes"][
        "anchor"
    ]["flip"]
    for i in flips:
        b[i] = 1 - b[i]
    result = {}
    for name, d in [("fp", 1), ("fn", 0)]:
        files = empty = miss = 0
        runs = []
        for _, ii in groupby(range(len(g)), g.__getitem__):
            x = list(ii)
            e = [int(b[i] == d and y[i] != d) for i in x]
            if not any(e):
                continue
            files += 1
            if not any((y if d else b)[i] for i in x):
                empty += sum(e)
            elif not any(y[i] and b[i] for i in x):
                miss += sum(e)
            runs.extend(len(list(w)) for k, w in groupby(e) if k)
        r = dict(
            count=sum(runs),
            recordings=files,
            whole=empty,
            disjoint=miss,
            lengths={str(i): v for i, v in sorted(Counter(runs).items())},
        )
        result[name] = r
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    data = {p: errors(p) for p in ["valid", "cal"]}
    path = RES / "runs75.json"
    if ap.parse_args().write:
        RES.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
    if data != json.loads(path.read_text()):
        raise ValueError("counts")
    print(data)
