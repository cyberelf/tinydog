"""Recompute vote histograms from the public per-window decisions. Python stdlib."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "dog-teacher-v16"
sys.path.insert(0, str(OLD if OLD.is_dir() else ROOT.parent / "v16"))
from paired16 import check, rows


def verify():
    check(ROOT)
    pairs = json.loads((ROOT / "results/paired.json").read_text())
    for p, rec in pairs.items():
        r = json.loads((ROOT / "results" / (p + "_agreement28.json")).read_text())
        y, prior, _ = rows(p)

        def output(key, prior=prior, rec=rec):
            x = prior.copy()
            for j in rec["changes"][key]["flip"]:
                x[j] = 1 - x[j]
            return x

        base = output("reference")
        models = [output("family_" + k) for k in r["models"]]
        vote = output("vote")
        tally = Counter()
        for i, t in enumerate(y):
            n = sum(q[i] for q in models)
            after = int(2 * n > len(models) or (2 * n == len(models) and base[i] == 1))
            if after != vote[i]:
                raise ValueError("vote")
            if base[i] != t:
                tally[sum(z[i] == t for z in models)] += 1
        hist = [tally[k] for k in range(len(models) + 1)]
        z = r["errors"]["all"]
        if (
            hist != z["counts"]
            or sum(hist) != z["total"]
            or hist[0] != z["no_correction"]
        ):
            raise ValueError("vote histogram")
        if sum(hist[len(models) // 2 + 1 :]) != z["rescued_by_majority"]:
            raise ValueError("majority correction")
        for field in ["counts", "total", "no_correction", "rescued_by_majority"]:
            parts = [v[field] for k, v in r["errors"].items() if k != "all"]
            value = (
                list(map(sum, zip(*parts, strict=True)))
                if field == "counts"
                else sum(parts)
            )
            if value != z[field]:
                raise ValueError(field)
        print(p, "baseline errors", sum(hist), "missed by every family", hist[0])


if __name__ == "__main__":
    verify()
