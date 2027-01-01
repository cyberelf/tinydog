"""Verify both frozen predictions prior to opening the original reference files."""

import argparse
import json
from pathlib import Path

import numpy as np
from cache11 import index
from check88 import check, rebuild, reference
from lock88 import NAMES, PARTS, RES, SEALED, STORE, create, digest, sha, verify
from sklearn.metrics import confusion_matrix
from targets import wins


def unseal():
    key = verify()
    seal = json.loads(SEALED.read_text())
    if seal["id"] != key:
        raise ValueError("id")
    z = {}
    for p in PARTS:
        path = STORE / (p + ".npz")
        s = seal["predictions"][p]
        if s["scores"] != sha(path):
            raise ValueError("values")
        with np.load(path) as a:
            if set(a.files) != {"lock", *NAMES[p]} or a["lock"].item() != key:
                raise ValueError("unexpected variant")
            z[p] = {k: a[k] for k in NAMES[p]}
        for k, x in z[p].items():
            if (
                not np.isfinite(x).all()
                or digest((x >= 0).astype(int).tolist()) != s["bits"][k]
            ):
                raise ValueError("threshold")
    return z


def verify_reference(p, d, v6, v10):
    y = np.asarray(d["y"], bool)
    local = json.loads((v10 / "local" / (p + ".json")).read_text())
    files = index(p)["files"]
    grouped = []
    with np.load(v6 / "results" / (p + "_truth.npz")) as f:
        np.testing.assert_array_equal(y, f["y"].reshape(-1).astype(bool))
    with np.load(v6 / "results" / (p + "_scores.npz")) as f:
        if not np.array_equal(8000 * np.array(d["j"]), f["offsets"]):
            raise ValueError("offset")
        ids = {}
        for u in f["groups"]:
            grouped.append(ids.setdefault(u, len(ids)))
    if d["g"] != grouped:
        raise ValueError("group")
    truth = []
    for i, (r, f) in enumerate(zip(local, files, strict=True)):
        if i != r["idx"] or f[1] != r["samples"] or d["i"][len(truth)] != i:
            raise ValueError("reference order")
        truth.extend(wins(r["reference"], f[1]))
    np.testing.assert_array_equal(truth, y)
    return y


def publish(k, v):
    path = RES / (k + "88.json")
    if path.is_file():
        if json.loads(path.read_text()) != v:
            raise ValueError("different result")
    else:
        create(path, v)


def grade(v6, v10):
    z = unseal()
    deltas = {}
    tables = {}
    for p, a in z.items():
        d = reference(p)
        y = verify_reference(p, d, v6, v10)
        old = np.asarray(d["v12"], bool)
        deltas[p] = {k: np.flatnonzero((v >= 0) != old).tolist() for k, v in a.items()}
        for k, v in a.items():
            tn, fp, fn, tp = confusion_matrix(y, v >= 0).ravel()
            tables[p, k] = [tp, fp, fn, tn]
    m = rebuild(deltas)
    for (p, k), v in tables.items():
        if v != [m[p][k]["windows"][s] for s in ("tp", "fp", "fn", "tn")]:
            raise ValueError("independent count")
    publish("changes", deltas)
    publish("metrics", m)
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--v10", type=Path, required=True)
    a = parser.parse_args()
    grade(a.v6, a.v10)
