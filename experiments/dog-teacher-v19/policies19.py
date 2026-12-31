"""Transfer a fold's timing cut unchanged to file-only examples and compare gates."""

import argparse

import numpy as np
from aggregate14 import FILE, evaluate, fold_data
from bytype14 import sets, summarize
from files19 import RES
from fit12 import load
from learning import report, save, threshold


def plain(key, fields):
    cy, wy, y, g, h, ss, fc, fw = fields
    z, t = [load(p, key) for p in ["cal", "weak"]]
    out = np.full(len(g), np.nan)
    wk = np.full(len(h), np.nan)
    cuts = []
    for f in range(5):
        train = ((fc >= 0) & (fc != f))[g]
        cut = threshold(z[train], y[train])[0]
        cuts.append(cut)
        ok = fc[g] == f
        out[ok] = z[ok] - cut
        ok = fw[h] == f
        wk[ok] = t[ok] - cut
    dev = (fc >= 0)[g]
    label = fw >= 0
    final = threshold(z[dev], y[dev])[0]
    measure = dict(
        cal=report(y[dev], out[dev] >= 0),
        weak=report(wy[label], np.maximum.reduceat(wk, ss)[label] >= 0),
        negative_windows=int(((wk >= 0) & ~wy[h]).sum()),
        cuts=cuts,
        cut=final,
    )
    return measure, out, wk


def run(keys, name):
    fields = fold_data()
    out = {}
    fc, y, cases = sets()
    for key in keys:
        item, z, _ = plain(key, fields)
        item["types"] = summarize(y, z >= 0, fc, cases)
        gated = evaluate(FILE, [key], fields)
        candidate = {"plain": item, **gated}
        out[key] = candidate
        for k, r in candidate.items():
            if k in (
                "plain",
                "conditional_bounded",
                "conditional_guard",
                "conditional_soft",
                "near_guard",
            ):
                q, w = r["cal"], r["weak"]
                print(
                    key,
                    k,
                    q["tp"],
                    q["fp"],
                    q["fn"],
                    "weak",
                    w["tp"],
                    w["fp"],
                    w["fn"],
                    r["negative_windows"],
                    flush=True,
                )
    save(out, RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    args = ap.parse_args()
    run(args.keys, args.name)
