"""Stratify errors by the unmodified duration of overlap and gaps on development folds."""

import argparse
import json

import numpy as np
from cells25 import RES
from clean14 import usable
from compare21 import policy, single, styles
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import report, save


def detail(p, name):
    g, st = boundaries(p)
    keep = usable(p)[g]
    y = truth(p)
    overlaps, distance = gaps(refs(p), g, st)
    if not np.array_equal(overlaps > 0, y):
        raise ValueError("annotation bounds")
    doc = json.loads((RES / (name + ".json")).read_text())
    from check25 import design

    combos = {"baseline": [], **design(p, name == "more25")}
    hit = np.maximum.reduceat(y, st)[g]
    masks = dict(
        short=y & (overlaps <= 0.35),
        long=y & (overlaps > 0.35),
        empty=~hit,
        near=~y & hit & (distance <= 0.5),
        far=~y & hit & (distance > 0.5),
    )
    if not (np.stack(list(masks.values())).sum(0) == 1).all():
        raise ValueError("categories")
    data = {}
    for k in [
        "baseline",
        "direct",
        "crf",
        "hazard",
        "crf_mix",
        "hazard_mix",
        "boundaries",
    ]:
        keys = combos[k]
        z = policy(p, keys, doc["scene"])[0]
        if doc["extend"]:
            b = policy(p, keys + doc["extend"], doc["scene"])[0]
            z = styles(z, b, g, st)["confirmed"]
        choices = {"oof": z}
        if len(keys) == 1:
            choices["single"] = single(p, keys[0])
        for label, r in choices.items():
            pred = r >= 0
            result = report(y[keep], pred[keep])
            if result != doc["results"][k][label]:
                raise ValueError(k)
            desc = {}
            for t, m in masks.items():
                q = keep & m
                desc[t] = dict(total=int(q.sum()), errors=int(((pred != y) & q).sum()))
            misses = int((keep & y & ~np.maximum.reduceat(pred, st)[g]).sum())
            data[k + "_" + label] = dict(breakdown=desc, whole_miss=misses)
            print(
                name, k, label, [i["errors"] for i in desc.values()], misses, flush=True
            )
    save(data, RES / (name + "_durations.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=["voice25", "home25", "more25"])
    for name in ap.parse_args().names:
        detail("valid" if name == "voice25" else "cal", name)
