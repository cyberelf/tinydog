"""Build training-only exclusions from the duplicate audit, without consulting any labels.
Validation/calibration makes the model data-dependent, so audit those inputs too.
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from cache11 import index
from learning import save
from marks14 import STORE

from domain14 import RES

FIT = ("room", "strong", "extra", "animal", "background", "supplement")
DEVEL = ("cal", "weak", "valid", "animaldev")
HIST = ("fresh", "test", "public", "external")


def reviewed(k):
    return json.loads((STORE / ("support_" + k + ".json")).read_text())


def clusters(rows):
    parent = {}

    def slot(i):
        a = parent.setdefault(i, i)
        if a != i:
            parent[i] = slot(a)
        return parent[i]

    for r in rows:
        if not r["broad"]:
            continue
        l, u = slot(tuple(r["a"])), slot(tuple(r["b"]))
        if l != u:
            parent[u] = l
    groups = defaultdict(list)
    for k in parent:
        groups[slot(k)].append(k)
    return sorted([sorted(g) for g in groups.values()])


def create(extra=False):
    excluded = defaultdict(set)
    conservative = defaultdict(set)
    touched = defaultdict(set)
    for k in ["eval_duplicates14", "dev_duplicates14"] + (
        ["new_duplicates14"] if extra else []
    ):
        for r in reviewed(k):
            p, i = r["a"]
            q, j = r["b"]
            assert p in FIT + DEVEL + ("synthetic", "domestic") and q in HIST + DEVEL
            assert p not in HIST
            if r["broad"]:
                excluded[p].add(i)
                touched[q].add(j)
            if r["broad"] or abs(r["ncc"]) >= 0.90:
                conservative[p].add(i)
    present = FIT + DEVEL + (("synthetic", "domestic") if extra else ())
    obj = dict(
        files={p: len(index(p)["files"]) for p in present},
        exclude={p: sorted(excluded[p]) for p in present},
        strict={p: sorted(conservative[p]) for p in present},
    )
    pilot = clusters(reviewed("pilot14"))
    obj["supplement_clusters"] = [[i for p, i in g] for g in pilot]
    summary = dict(
        excluded={p: len(excluded[p]) for p in present},
        strict={p: len(conservative[p]) for p in present},
        affected_for_sensitivity={p: len(touched[p]) for p in HIST},
        supplement_cluster_sizes=sorted(map(len, pilot), reverse=True),
    )
    obj["summary"] = summary
    print(summary, flush=True)
    target = RES / ("clean14.json" if extra else "separate14.json")
    save(obj, target)
    # This supplemental mask is only for reporting. No benchmark is filtered at inference.
    save(
        {p: sorted(touched[p]) for p in HIST},
        STORE / ("sensitivity14.json" if extra else "sensitivity_base14.json"),
    )


def usable(p, strict=False, extra=False):
    if p in HIST:
        raise ValueError("evaluation inputs must not be removed")
    file = RES / (
        "clean14.json" if extra or p in ("synthetic", "domestic") else "separate14.json"
    )
    out = json.loads(file.read_text())
    n = out["files"][p]
    if len(index(p)["files"]) != n:
        raise ValueError("training partition mismatch")
    x = np.ones(n, bool)
    x[out["strict" if strict else "exclude"][p]] = False
    return x


def unique_reviews(usable_ids):
    disjoint = set(usable_ids)
    for ids in json.loads((RES / "separate14.json").read_text())["supplement_clusters"]:
        present = sorted(disjoint.intersection(ids))
        disjoint.difference_update(present[1:])
    return disjoint


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="store_true")
    create(ap.parse_args().extra)
