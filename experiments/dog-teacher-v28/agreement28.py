"""Measure error overlap on unchanged grouped development folds. This is diagnostic only."""

import argparse
from pathlib import Path

import numpy as np
from clean14 import usable
from compare21 import policy, single
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import report, save
from switch18 import styles

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
FAMILIES = {
    "valid": {
        "timing": ["b14_shape", "b14_tracks"],
        "text": ["b16_a12", "b16_a23"],
        "temporal": ["b18_chain", "b18_eff", "b18_rpt"],
        "interaction": ["b19_review", "b19_agree"],
        "slices": ["b21_full1_or", "b21_full2"],
        "species": ["b22_dog", "b22_dual"],
        "mix": ["b24_ref", "b24_light", "b24_cb"],
        "interval": ["b25_direct", "b25_crf_mix", "b25_hazard_mix"],
        "sources": ["b27_addon", "b27_full"],
    },
    "cal": {
        "time": ["w14_all", "w14_near", "w14_event"],
        "text": ["w16_a12", "w16_a23"],
        "joint": ["w17_generic", "w17_expert", "w17_orig"],
        "temporal": ["w18_chain", "w18_eff", "w18_rpt"],
        "interaction": ["w19_review", "w19_agree"],
        "slices": ["w21_full1_or", "w21_full2"],
        "species": ["w22_pair", "w22_dual"],
        "mix": ["w24_ref", "w24_cb", "w24_light"],
        "interval": ["w25more_direct", "w25more_crf_mix", "w25more_hazard_mix"],
        "extra": ["w26_bag_base", "w26_lgb_hard", "w26_lgb_soft"],
    },
}


def reference(p):
    if p == "cal":
        return policy(p, [])[0]
    if p != "valid":
        raise ValueError(p)
    scene = ["v20_" + k for k in ("wav", "yam", "question", "shape")]
    return styles(
        policy(p, [], scene)[0], policy(p, ["b18_chain"], scene)[0], *boundaries(p)
    )["confirmed"]


def subsets(p):
    y = truth(p)
    g, st = boundaries(p)
    w = usable(p)[g]
    overlap, distance = gaps(refs(p), g, st)
    yes = np.maximum.reduceat(y, st)[g]
    masks = {
        "empty": ~yes,
        "near": ~y & yes & (distance <= 0.5),
        "far": ~y & yes & (distance > 0.5),
        "short": y & (overlap <= 0.35),
        "long": y & (overlap > 0.35),
    }
    if not (np.stack(list(masks.values())).sum(0) == 1).all():
        raise ValueError("split")
    return w, y, g, st, masks


def summary(p):
    ok, y, g, _st, sub = subsets(p)
    baseline = reference(p) >= 0
    wrong = (baseline != y) & ok
    out = {}
    votes = []
    for k, names in FAMILIES[p].items():
        signals = np.stack([single(p, n) for n in names])
        if not np.array_equal(np.isfinite(signals).all(0), ok):
            raise ValueError("held out")
        group = signals.clip(-5.0, 5.0).mean(0) >= 0
        votes.append(group)
        out[k] = {
            "keys": names,
            "score": report(y[ok], group[ok]),
            "fixed": int((wrong & (group == y)).sum()),
            "added": int(((~wrong) & ok & (group != y)).sum()),
        }
    hit = (np.stack(votes) == y).sum(0)
    hard = wrong & (hit == 0)
    table = {}
    for label, select in {"all": np.ones_like(ok), **sub}.items():
        use = wrong & select
        row = {
            "total": int(use.sum()),
            "files": len(np.unique(g[use])),
            "no_correction": int((hard & select).sum()),
            "files_no_correction": len(np.unique(g[hard & select])),
            "rescued_by_majority": int((use & (2 * hit > len(votes))).sum()),
            "counts": np.bincount(hit[use], minlength=len(votes) + 1).tolist(),
        }
        table[label] = row
        print(p, label, *list(row.values())[:-1], flush=True)
    combos = np.stack(votes)
    pred = (combos.sum(0) * 2 > len(votes)) | (
        (combos.sum(0) * 2 == len(votes)) & baseline
    )
    r = {
        "baseline": report(y[ok], baseline[ok]),
        "votes": report(y[ok], pred[ok]),
        "models": out,
        "errors": table,
    }
    print("vote", r["votes"], flush=True)
    save(r, RES / (p + "_agreement28.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=FAMILIES)
    for k in ap.parse_args().parts:
        summary(k)
