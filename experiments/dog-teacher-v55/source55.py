"""Create cross-fitting groups based exclusively on training audio and provenance."""

import argparse
import json
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from learn13 import refs, truth
from learning import save
from marks14 import STORE
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
FAMILIES = {"b55": ["strong"], "w55": ["room", "extra", "animal"]}
SCAN = "training_similarity55"


def screen():
    import shared14
    import support14

    a = shared14.RES
    b = support14.RES
    try:
        shared14.RES = RES
        support14.RES = RES
        parts = [p for fam in FAMILIES.values() for p in fam]
        shared14.scan(parts, parts, SCAN)
        support14.assess(SCAN)
    finally:
        shared14.RES = a
        support14.RES = b


def build():
    edges = json.loads((STORE / ("support_" + SCAN + ".json")).read_text())
    parent = {}

    def root(i):
        while i != parent.setdefault(i, i):
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    data = {}
    for p in {q for family in FAMILIES.values() for q in family}:
        ok = usable(p)
        meta = refs(p)
        seq = index(p)["files"]
        if len(meta) != len(seq):
            raise ValueError("source")
        data[p] = (ok, meta)
        for i in np.flatnonzero(ok):
            n = seq[i][0]
            if p == "strong":
                video = Path(n).stem.split("+")[1]
                join((p, int(i)), ("channel", meta[i]["source"]))
            else:
                video = meta[i]["source"]
            join((p, int(i)), ("video", video))
    for row in edges:
        if not row["broad"]:
            continue
        a, b = tuple(row["a"]), tuple(row["b"])
        if data[a[0]][0][a[1]] and data[b[0]][0][b[1]]:
            join(a, b)
    # Link duplicates before the fold assignment. Neither model uses the keys.
    book = {}
    parts = []
    for family in FAMILIES.values():
        parts.extend(family)
    for p in parts:
        ok = data[p][0]
        groups = np.full(len(ok), -1)
        for i in np.flatnonzero(ok):
            a = root((p, int(i)))
            groups[i] = book.setdefault(a, len(book))
        np.save(CACHE / p / "group55.npy", groups)
    report = {}
    for name, family in FAMILIES.items():
        all_labels = []
        all_groups = []
        for p in family:
            ok = data[p][0]
            all_labels.append(truth(p, "dog")[ok])
            all_groups.append(np.load(CACHE / p / "group55.npy")[ok])
        groups = np.concatenate(all_groups)
        y = np.concatenate(all_labels)
        fold = np.full(len(y), -1)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=5501)
        rows = []
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            if len(np.intersect1d(groups[tr], groups[te])):
                raise ValueError("overlap")
            fold[te] = k
            rows.append(
                {
                    "files": len(te),
                    "positive": int(y[te].sum()),
                    "groups": len(np.unique(groups[te])),
                }
            )
        if (fold < 0).any():
            raise ValueError("coverage")
        i = 0
        for p in family:
            ok = data[p][0]
            z = np.full(len(ok), -1)
            z[ok] = fold[i : i + ok.sum()]
            i += int(ok.sum())
            np.save(CACHE / p / "split55.npy", z)
        if i != len(fold):
            raise ValueError("order")
        report[name] = {
            "groups": len(np.unique(groups)),
            "files": len(y),
            "positive": int(y.sum()),
            "folds": rows,
        }
        print(name, report[name], flush=True)
    save(report, RES / "sources55.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    if ap.parse_args().scan:
        screen()
    build()
