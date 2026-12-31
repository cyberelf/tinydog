"""Characterise dev errors by distance to a labelled interval and source group."""

import json
from collections import Counter

import numpy as np
from cache11 import CACHE, index
from combine11 import calibrate, primary
from fit12 import RES
from learning import display, save, stats, training_truth

OLD = [
    "tag_strong",
    "context_strong",
    "extend_strong",
    "dense_strong_bare",
    "dense_strong_all",
]
BASE = OLD + [
    "dense_strong_embed",
    "dense_strong_complete",
    "seq_strong_embed",
    "seq_strong_all",
    "enhanced_strong",
    "join12_strong",
    "b12_edge",
    "b12_skill",
    "b12_transfer",
    "t12_full",
    "t12_cp",
    "t12_as",
]


def details(p, z):
    if p not in ["valid", "cal"]:
        raise ValueError(p)
    files = index(p)["files"]
    items = json.loads((CACHE / p / "supervision.json").read_text())
    y = training_truth(p)
    cases = Counter()
    bad = Counter()
    offset = 0
    nfiles = 0
    for f, ((_, n, _, _), r) in enumerate(zip(files, items, strict=True)):
        size = max(1, n // 8000 - 1)
        d = z[offset : offset + size]
        t = y[offset : offset + size]
        a, b = np.where((d >= 0) != t)[0], r["broad"]
        nfiles += int(len(a) > 0)
        for i in a:
            l = i * 0.5
            ov = max((min(j, l + 1) - max(h, l) for h, j in b), default=-100)
            if t[i]:
                assert ov > 0
                code = "miss"
                if not np.any(d >= 0):
                    pos = "no-file"
                elif ov <= 0.1:
                    pos = "short"
                elif ov <= 0.25:
                    pos = "medium"
                else:
                    pos = "interior"
            else:
                assert ov <= 0
                code = "fp"
                pos = (
                    "absent"
                    if not b
                    else "near"
                    if ov > -0.1
                    else "close"
                    if ov > -0.5
                    else "far"
                )
            bad[f] += 1
            cases[code + "_" + pos] += 1
        offset += size
    assert offset == len(y) == len(z)
    out = dict(categories=cases, affected=nfiles, worst=bad.most_common(12))
    print(p, out, flush=True)
    return out


def blend(name="v12base", members=BASE):
    p = "valid"
    for k in members:
        display(k, stats(primary(p, k), training_truth(p)))
    config, z = calibrate(p, name, members, keep=False)
    print(dict(zip(members, np.round(config["model"]["weight"], 3))))
    config["errors"] = details(p, z)
    save(config, RES / (name + ".json"))
    np.save(CACHE / p / (name + ".npy"), z)
    return config, z


if __name__ == "__main__":
    blend()
