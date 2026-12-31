"""Search training recordings for possible dropped sound events, without relabeling.
Each vote is taken at the same acoustic frame. Agreement is evidence, not truth.
Only train partitions can write training weights.
"""

import argparse

import numpy as np
from cache11 import CACHE, index
from learn13 import RES, TRAIN, refs, truth
from learning import save
from tables11 import layout, maps


def votes(p):
    q = maps(p, ["atst", "passt", "m2d", "asit", "asbeats"])
    q = [x[:, 768:] if x.shape[1] == 788 else x[:, :20] for x in q]
    # Use the fourth largest out of five independently evaluated scores.
    score = np.sort(np.stack([x[:, :8].max(1) for x in q], 1).astype("f"), axis=1)
    names = np.mean([x[:, :8].astype("f") for x in q], axis=0)
    confuser = np.mean([x[:, 10:12].max(1).astype("f") for x in q], axis=0)
    return score, names, confuser


def views(p):
    if p not in (*TRAIN, "animaldev", "cal", "valid"):
        raise ValueError("not for historical or reserved benchmarks")
    files = index(p)["files"]
    data = refs(p)
    g, a, b = layout(files)
    score, types, cat = votes(p)
    left = np.array([f[2] for f in files])[g]
    t = np.minimum(a[:, None] + np.arange(25), b[:, None] - 1)
    # Confidence under two consensus rules plus similarity with labeled events.
    v = score[:, 1]
    median = score[:, 2]
    frames = v[t]
    high = np.sort(frames, axis=1)[:, -2]
    p70 = np.sort(median[t], axis=1)[:, -3]
    preference = (types.max(1) - cat)[t].max(1)
    outside = np.zeros(len(g), bool)
    away = np.zeros(len(g), bool)
    types_at_reference = np.full((len(files), 8), -99.0, "f")
    frames_ref = np.zeros(len(score), bool)
    starts = np.r_[0, np.bincount(g).cumsum()]
    for i, (row, f) in enumerate(zip(data, files, strict=True)):
        l, r = starts[i : i + 2]
        left, right = f[2:]
        pos = np.arange(r - l) * 0.5
        gap = np.full(r - l, np.inf)
        for u, w in row["broad"]:
            gap = np.minimum(gap, np.maximum(u - pos - 1, pos - w))
            begin = int(u * 25)
            end = int(np.ceil(w * 25))
            frames_ref[min(right, left + begin) : min(right, left + end)] = True
        outside[l:r] = gap >= 0.35
        away[l:r] = gap >= 1.0
        z = frames_ref[left:right]
        if z.any():
            types_at_reference[i] = types[left:right][z].max(0)
    inwin = types[t].max(1)
    family = np.minimum(types_at_reference[g], inwin).max(1)
    return dict(
        frames=v,
        reference=frames_ref,
        high=high,
        med=p70,
        catmargin=preference,
        same=family,
        outside=outside,
        away=away,
        group=g,
        local=types,
    )


def masks(p):
    h = views(p)
    g = h["group"]
    y = truth(p)
    pos = truth(p, "dog")
    # No presumed correction for an otherwise negative file. No changes to any positives.
    obvious = (h["high"] >= -0.65) & (h["catmargin"] > 1.7)
    plausible = (h["med"] >= -1.75) & (h["catmargin"] > 0.75)
    conflict = ~y & pos[g] & h["outside"]
    mismatch = conflict & obvious
    recurring = np.unique(g[mismatch & h["away"]])
    suspicious = np.isin(g, recurring)
    repeat = conflict & plausible & suspicious
    broad = (~y) & pos[g] & (obvious | (plausible & (h["same"] >= -1.8)))
    labels = dict(obvious=mismatch, repeat=repeat, broad=broad)
    return h, labels


def summary(p):
    h, m = masks(p)
    g = h["group"]
    y = truth(p)
    print(
        p,
        "thresholds",
        np.round(np.percentile(h["high"][y], [10, 30, 50, 70, 90]), 2),
        flush=True,
    )
    out = {}
    for name, u in m.items():
        z = np.bincount(g, weights=u)
        out[name] = dict(
            windows=int(u.sum()),
            files=int((z > 0).sum()),
            four_or_more=int((z >= 4).sum()),
            distance_ge_1s=int((u & h["away"]).sum()),
        )
    print(p, out, flush=True)
    if p in TRAIN:
        np.savez(CACHE / p / "uncertain13.npz", **m, frames=h["frames"])
        save(out, RES / ("conflicts13_" + p + ".json"))
    return h, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    args = ap.parse_args()
    for p in args.parts:
        summary(p)
