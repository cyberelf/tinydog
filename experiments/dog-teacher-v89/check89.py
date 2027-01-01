"""Independently recount unanimous errors, concentrations and clip rejections."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def version(i):
    return next(
        p
        for p in [ROOT.parent / f"dog-teacher-v{i}", ROOT.parent / f"v{i}"]
        if p.is_dir()
    )


sys.path.insert(0, str(version(88)))
from check88 import read, reference


def check():
    result = json.loads((ROOT / "results" / "diagnosis89.json").read_text())
    for p, m in result.items():
        ref = reference(p)
        y = ref["y"]
        bank = {"v12": ref["v12"]}
        for k, indices in read("changes")[p].items():
            a = ref["v12"].copy()
            for i in indices:
                a[i] = 1 - a[i]
            bank[k] = a
        pred = bank["v87"]
        misses = [0] * (max(ref["i"]) + 1)
        veto = {}
        for i, (file, truth, z) in enumerate(zip(ref["i"], y, pred, strict=True)):
            misses[file] += int(z != truth)
            if p == "fresh":
                a = veto.setdefault(file, dict(index=file, positive=0, lost=0, saved=0))
                a["positive"] += truth
                if bank["v78"][i] != z:
                    assert z == 0
                    a["lost" if truth else "saved"] += 1
        if p == "fresh":
            assert [v for v in veto.values() if v["lost"] + v["saved"] > 0] == m[
                "review"
            ]
        assert sum(i > 0 for i in misses) == m["with_errors"]
        for count, quantity in m["concentration"].items():
            assert sum(sorted(misses)[-int(count) :]) == quantity
        for k, v in m["models"].items():
            fp = sum(v["distance"]["fp"].values())
            fn = sum(v["distance"]["fn"].values())
            tab = read("metrics")[p][k]["windows"]
            assert (fp, fn) == (tab["fp"], tab["fn"])

        def verify(key, values):
            h = m["shared"][key]
            assert len(values) == h["columns"]
            tp = fp = 0
            total = 0
            for v, row in zip(y, zip(*values, strict=True), strict=True):
                if len(set(row)) == 1:
                    total += 1
                    tp += int(v == 1 and not row[0])
                    fp += int(v == 0 and row[0])
            assert (total, tp, fp) == (
                h["unanimous"],
                h["wrong_when_positive"],
                h["wrong_when_negative"],
            )

        all_cols = list(bank.values())
        verify("family", all_cols)
        for i in [8, 11, 12]:
            with (version(i) / "results" / (p + ".csv")).open() as f:
                rows = csv.reader(f)
                next(rows)
                arr = list(zip(*[[int(c) for c in row] for row in rows], strict=True))
                for k, r in [(0, "i"), (1, "g"), (2, "j"), (4, "y")]:
                    assert list(arr[k]) == ref[r]
                all_cols.extend(arr[5:])
        verify("including_old_experiments", all_cols)
    print("V89 verified two historical profiles")


if __name__ == "__main__":
    check()
