"""Separate the changes in ranking from the actual before/after alert decisions."""

import argparse
import json

import numpy as np
from clean14 import usable
from compare21 import single
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import save
from model58 import RES
from paired16 import flips


def examine(p):
    if p not in ("valid", "cal"):
        raise ValueError("development only")
    voice = p == "valid"
    branch = "b58" if voice else "w58more"
    g, st = boundaries(p)
    y = truth(p)
    keep = usable(p)[g]
    present = truth(p, "dog")[g]
    overlap, distance = gaps(refs(p), g, st)
    assert np.array_equal(overlap > 0, y)
    models = {
        "ref": branch[0] + "24_ref",
        "plus": branch + "_plus",
        "combined": branch + "_combined",
    }
    decisions = {k: single(p, name) >= 0 for k, name in models.items()}
    meta = json.loads((RES / (branch + ".json")).read_text())["results"]
    for k, a in decisions.items():
        r = meta[k]["single"]
        if r["tp"] != int((a & y & keep).sum()) or r["fp"] != int(
            (a & ~y & keep).sum()
        ):
            raise ValueError("reference mismatch")
    groups = {
        "all": keep,
        "positive": y,
        "short": y & (overlap <= 0.35),
        "long": y & (overlap > 0.35),
        "empty": ~present & ~y,
        "edge": present & ~y & (distance <= 0.5),
        "far": present & ~y & (distance > 0.5),
    }
    out = {}
    for k in ["plus", "combined"]:
        a, b = decisions["ref"], decisions[k]
        gain = np.add.reduceat(((a != y).astype(int) - (b != y).astype(int)) * keep, st)
        row = {
            "better_files": int((gain > 0).sum()),
            "worse_files": int((gain < 0).sum()),
            "changed_files": int(np.maximum.reduceat((a != b) & keep, st).sum()),
        }
        for key, subset in groups.items():
            use = keep & subset
            row[key] = {
                "count": int(use.sum()),
                "before": int((a[use] != y[use]).sum()),
                "after": int((b[use] != y[use]).sum()),
                **flips(y[use].tolist(), a[use].tolist(), b[use].tolist()),
            }
        if row["all"]["count"] != sum(
            row[tag]["count"] for tag in ("short", "long", "empty", "edge", "far")
        ):
            raise ValueError("coverage")
        print(
            p,
            k,
            row["better_files"],
            row["worse_files"],
            row["all"],
            [
                row[tag]["before"] - row[tag]["after"]
                for tag in ("short", "long", "empty", "edge", "far")
            ],
            flush=True,
        )
        out[k] = row
    save(out, RES / (p + "_errors58.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        examine(p)
