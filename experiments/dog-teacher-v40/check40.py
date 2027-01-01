"""Score recording-level retrieval and local retrieval separately and jointly."""

import argparse

import numpy as np
from clean14 import usable
from compare21 import policy, single, styles
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from record16 import Record
from retrieve40 import PARTS, RES, ROOT
from uncertainty19 import run
from vote40 import recipes


def options(b):
    x = {k: b + "_vote_" + k for k in recipes()}
    local = list(x.values())
    scene = ["file_" + k for k in local]
    ablations = {k: (["file_" + v], [v]) for k, v in x.items()}
    return {
        **ablations,
        "file": (scene, []),
        "local": ([], local),
        "all": (scene, local),
    }


def evaluate(b, record=None):
    tag = b + "_scores"
    p = "valid" if PARTS[b] == "strong" else "cal"
    g, st = boundaries(p)
    ok = usable(p)
    y = truth(p)
    result = {}
    default = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    for mode, (sc, tm) in {"anchor": ([], []), **options(b)}.items():
        a, ca = policy(p, tm, default + sc)
        cb = None
        if p == "valid":
            z, cb = policy(p, tm + ["b18_chain"], default + sc)
            a = styles(a, z, g, st)["confirmed"]
        row = {"primary": ca, "alternate": cb}
        opts = {"oof": a}
        if len(tm) == 1:
            opts["single"] = single(p, tm[0])
        for n, q in opts.items():
            if not np.array_equal(np.isfinite(q), ok[g]):
                raise ValueError("held out mask")
            if record is not None:
                record.put(p, b + "_" + mode + "_" + n, q, [tag, mode, n])
                continue
            u = report(y[ok[g]], q[ok[g]] >= 0)
            r = report(truth(p, "dog")[ok], np.maximum.reduceat(q, st)[ok] >= 0)
            row[n] = u
            row[n + "_recording"] = r
            print(
                p,
                mode,
                n,
                u["tp"],
                u["fp"],
                u["fn"],
                round(100 * u["precision"], 2),
                round(100 * u["recall"], 2),
                "files",
                r["fp"],
                r["fn"],
                flush=True,
            )
        result[mode] = row
    if record is None:
        save(result, RES / (tag + ".json"))


def verify():
    rec = Record(ROOT)
    pairs = []
    for b, p in zip(PARTS, ("valid", "cal"), strict=True):
        evaluate(b, rec)
        for k in ("file", "local", "all", "contrast", "everything"):
            pairs.append((p, b + "_anchor_oof", b + "_" + k + "_oof"))
    rec.finish()
    run(ROOT, pairs, "intervals40")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("keys", nargs="+", choices=[*PARTS, "record"])
    for k in a.parse_args().keys:
        if k == "record":
            verify()
        else:
            evaluate(k)
