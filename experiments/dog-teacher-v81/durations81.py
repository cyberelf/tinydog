"""Count errors attributable to whole-recording misses by duration. No audio required."""

import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def folder(v):
    return next(
        r
        for r in [ROOT.parent / f"dog-teacher-v{v}", ROOT.parent / f"v{v}"]
        if r.is_dir()
    )


def data():
    with (folder(14) / "results/valid_fold14.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = [int(x["actual"]) for x in rows]
    initial = [int(x["decision"]) for x in rows]
    g = [int(x["recording"]) for x in rows]
    r = json.loads((folder(76) / "results/paired.json").read_text())["valid"]["changes"]
    B = json.loads((RES / "buckets81.json").read_text())
    result = {}
    for name in ["anchor", "either"]:
        b = initial.copy()
        for i in r[name]["flip"]:
            b[i] = 1 - b[i]
        table = {}
        for recording, seq in groupby(range(len(g)), g.__getitem__):
            ix = list(seq)
            p = [b[j] for j in ix]
            y = [labels[j] for j in ix]
            err = any(p) != any(y)
            for title in ("all", B[recording]):
                bucket = table.setdefault(title, Counter())
                bucket.update(
                    files=1,
                    windows=len(p),
                    tp=sum(a and t for a, t in zip(p, y, strict=True)),
                    fp=sum(a and not t for a, t in zip(p, y, strict=True)),
                    fn=sum(t and not a for a, t in zip(p, y, strict=True)),
                    whole_files=int(err),
                    whole_windows=sum(p) + sum(y) if err else 0,
                )
        result[name] = table
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    out = RES / "durations81.json"
    if ap.parse_args().write:
        from cache11 import index

        bins = [
            next(str(hi) for hi in [3, 4, 5, 7, 10, 9999] if n <= hi * 16000)
            for _, n, *_ in index("valid")["files"]
        ]
        (RES / "buckets81.json").write_text(json.dumps(bins) + "\n")
        out.write_text(json.dumps(data(), indent=2, sort_keys=True) + "\n")
    q = data()
    if q != json.loads(out.read_text()):
        raise ValueError("durations")
    for k, v in q.items():
        check = json.loads((RES / "whole81.json").read_text())[k]
        assert v["all"]["whole_files"] == sum(check["whole"].values())
        for e in ["fp", "fn"]:
            assert v["all"][e] == sum(check["windows"][e].values())
        assert (
            v["all"]["whole_windows"]
            == check["windows"]["fp"]["spurious"] + check["windows"]["fn"]["missed"]
        )
        print(k, v["all"])
