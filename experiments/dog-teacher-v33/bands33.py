"""Count errors by distance to a decision change, without moving any threshold."""

import argparse

import numpy as np
from agreement28 import reference
from cache11 import index
from clean14 import usable
from compare21 import describe, single
from field33 import PARTS, RES, ROOT, margin
from fit12 import boundaries
from learn13 import refs, truth
from learning import report, save
from record16 import Record
from record24 import add
from uncertainty19 import run


def distance(p):
    files = index(p)["files"]
    g, st = boundaries(p)
    c = refs(p)
    d = np.concatenate(
        [
            margin(0.5 + 0.5 * np.arange(n), r["broad"])
            for r, n in zip(c, np.bincount(g), strict=True)
        ]
    )
    if len(st) != len(files) or not np.array_equal(d > 0, truth(p)):
        raise ValueError("grid")
    return d, usable(p)[g]


def bands(p):
    d, keep = distance(p)
    y = d > 0.0
    limits = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
    code = np.searchsorted(limits, np.abs(d) - 1.0e-9)
    active = {str(int(r * 1000)) + "ms": code == j for j, r in enumerate(limits)}
    active["distant"] = (code == len(limits)) & np.isfinite(d)
    active["empty"] = ~np.isfinite(d)
    active["within100"] = code <= 2
    active["outside100"] = code > 2
    active["all"] = np.ones(len(d), bool)

    def calculate(z):
        if not np.array_equal(np.isfinite(z), keep):
            raise ValueError("mask")
        result = {}
        for tag, selection in active.items():
            ids = selection & keep
            a = report(y[ids], z[ids] >= 0)
            result[tag] = {
                "windows": int(ids.sum()),
                "tp": a["tp"],
                "fn": a["fn"],
                "fp": a["fp"],
            }
        return result

    return calculate


def base():
    for p in ["cal", "valid"]:
        table = bands(p)(reference(p))
        print(p, table["within100"], table["outside100"], table["all"], flush=True)
        save(table, RES / (p + "_base33.json"))


def cases():
    from signed33 import MODES

    out = {}
    for name, branch in zip(["voice33", "home33", "more33"], PARTS, strict=True):
        p = "valid" if branch == "b33" else "cal"
        q = {m: [branch + "_" + m] for m in MODES}
        q["full"] = q["cdf"] + q["scale"] + q["signed"]
        out[name] = (p, q)
    return out


def evaluate(name):
    p, models = cases()[name]
    scene = (
        ["v20_" + k for k in ["wav", "yam", "question", "shape"]]
        if p == "valid"
        else []
    )
    describe(p, name, models, scene, ["b18_chain"] if scene else [], RES)
    f = bands(p)
    rows = {k: f(single(p, v[0])) for k, v in models.items() if len(v) == 1}
    for k, r in rows.items():
        print(name, k, r["within100"], r["all"], flush=True)
    save(rows, RES / (name + "_bands.json"))


def record():
    obj = Record(ROOT)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for tag in v:
            if tag not in ["base", "full"]:
                pairs.append((p, name + "_base_single", name + "_" + tag + "_single"))
        pairs.append((p, name + "_baseline", name + "_full"))
    obj.finish()
    run(ROOT, pairs, "intervals33")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    for name in parser.parse_args().names:
        if name == "baseline":
            base()
        elif name == "record":
            record()
        else:
            evaluate(name)
