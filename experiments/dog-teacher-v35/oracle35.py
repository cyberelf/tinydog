"""Diagnostic only. Never write optimal thresholds, chosen labels or features."""

import numpy as np
from agreement28 import reference
from clean14 import usable
from damage34 import cues, folds
from fit12 import boundaries, load
from frontier35 import RES, limit
from learn13 import truth
from learning import save


def profile(y, q):
    order = np.argsort(-q, kind="stable")
    last = np.flatnonzero(np.r_[np.diff(q[order]) != 0, True])
    tp = y[order].cumsum()
    row = [[0, 0]]
    for k in last:
        if int(tp[k]) > row[-1][0]:
            row.append([int(tp[k]), int(k + 1 - tp[k])])
    return row


def untreated(p):
    home = p == "cal"
    d = cues(p)
    aux = cues("weak") if home else None
    z = np.full((1 if home else 3, len(d.g)), np.nan)
    for i, _, _, held, _, _, _, primary, _ in folds(p, d, aux):
        z[i, held[d.g]] = primary[held[d.g]]
    return z.mean(0)


def run(p):
    g, st = boundaries(p)
    y = truth(p)
    good = usable(p)
    if p == "cal":
        keys = [
            "w19_review",
            "w24_light",
            "w25more_direct",
            "w26_cat_negative",
            "w29_condition",
            "w31_weighted",
        ]
    else:
        keys = [
            "b19_review",
            "b24_light",
            "b25_direct",
            "b27_full",
            "b29_condition",
            "b31_weighted",
        ]
    inputs = {"baseline": reference(p), "local": untreated(p)}
    inputs.update({k: load(p, k) for k in keys})
    rows = {}
    stats = {}
    for name, score in inputs.items():
        if not np.isfinite(score[good[g]]).all():
            raise ValueError("bad input")
        all_profiles = []
        for k, (i, j) in enumerate(zip(st, np.r_[st[1:], len(y)], strict=True)):
            if good[k] and y[i:j].any():
                all_profiles.append(profile(y[i:j], score[i:j]))
        rows[name] = sorted(all_profiles)
        r = limit(rows[name])
        stats[name] = r
        a = r["best_precision_at_recall95"]
        print(
            p,
            name,
            round(r["balanced"]["f1"] * 100, 2),
            a["tp"],
            a["fp"],
            round(a["precision"] * 100, 2),
            r["can_reach"],
            flush=True,
        )
    save(rows, RES / (p + "_profiles35.json"))
    save(stats, RES / (p + "_bounds35.json"))


if __name__ == "__main__":
    for p in ["valid", "cal"]:
        run(p)
