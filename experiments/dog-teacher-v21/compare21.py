"""Ablate grid sizes with identical held-out folds. Also check file-conditional boundary expansion."""

import argparse
import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from bytype14 import sets, summarize
from coarse21 import RES
from cross14 import change
from fit12 import boundaries, load
from gated15 import PRESENCE, REFERENCE
from learning import report, save
from learn13 import truth
from switch18 import styles
from voicegate13 import estimate
from combine11 import groups
from sklearn.model_selection import StratifiedGroupKFold
from learning import threshold


def policy(p, local, scene=(), only=False):
    bank = {}
    if p == "valid":
        k = "conditional_soft"
        fit = estimate(
            PRESENCE + list(scene), ([] if only else REFERENCE) + local, capture=bank
        )[k]
        return bank[k].mean(0), fit["rule"]
    if p != "cal":
        raise ValueError(p)
    k = "conditional_bounded"
    fit = evaluate(
        FILE + list(scene),
        ([] if only else TIME + TIMES["full"]) + local,
        fold_data(),
        capture=bank,
    )[k]
    return bank[k][0], fit["rule"]


def single(p, key):
    z = load(p, key)
    y = truth(p)
    if p == "valid":
        chan = groups(p)
        oof = np.full((3, len(y)), np.nan)
        for i, seed in enumerate([1203, 1213, 1217]):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr, held in cv.split(z[:, None], y, chan):
                cut = threshold(z[tr], y[tr])[0]
                oof[i, held] = z[held] - cut
        assert np.isfinite(oof).all()
        return oof.mean(0)
    fc = fold_data()[-2][boundaries(p)[0]]
    out = np.full(len(y), np.nan)
    for f in range(5):
        tr = (fc >= 0) & (fc != f)
        cut = threshold(z[tr], y[tr])[0]
        out[fc == f] = z[fc == f] - cut
    return out


def describe(p, name, variants, scene=(), bump=(), dest=RES, details=True):
    g, st = boundaries(p)
    y = truth(p)
    ref, _ = policy(p, [], scene)
    use = np.isfinite(ref)
    if bump:
        changed, _ = policy(p, list(bump), scene)
        ref = styles(ref, changed, g, st)["confirmed"]
    out = {}
    for tag, x in {"baseline": [], **variants}.items():
        z, rule = policy(p, x, scene)
        if bump:
            ext, alt = policy(p, x + list(bump), scene)
            z = styles(z, ext, g, st)["confirmed"]
        else:
            alt = None
        assert np.array_equal(np.isfinite(z), use)
        q = report(y[use], z[use] >= 0)
        d = change(y[use], ref[use] >= 0, z[use] >= 0)
        r = dict(oof=q, change=d, rule=rule, alternate=alt)
        a = None
        if len(x) == 1 and details:
            standalone = single(p, x[0])
            a = report(y[use], standalone[use] >= 0)
            r["single"] = a
            if p == "cal":
                fc, y_, cases = sets()
                assert np.array_equal(y, y_)
                r["type"] = summarize(y, standalone >= 0, fc, cases)
        print(
            p,
            tag,
            q["tp"],
            q["fp"],
            q["fn"],
            "P R F",
            "%.2f %.2f %.2f" % (q["precision"] * 100, q["recall"] * 100, q["f1"] * 100),
            ("standalone %.2f %.2f" % (a["precision"] * 100, a["recall"] * 100))
            if a
            else "",
            flush=True,
        )
        out[tag] = r
    save(dict(part=p, scene=scene, extend=bump, results=out), dest / (name + ".json"))
    return out


def cases(part):
    prefix = ("b21" if part == "valid" else "w21") + "_"

    def keys(n):
        return [prefix + k + str(n) for k in ["full", "near", "inside", "edge"]]

    ns = keys(1) + keys(2)
    ns += [prefix + "full1_or", prefix + "full1_mid"]
    return {
        **{k: [k] for k in ns},
        "halves": keys(1),
        "windows": keys(2),
        "mix": [prefix + "full1", prefix + "full2"],
        "both": keys(1) + keys(2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("name")
    ap.add_argument("--metric", action="store_true")
    a = ap.parse_args()
    scene = (
        ["v20_" + k for k in ["wav", "yam", "question", "shape"]] if a.metric else []
    )
    if a.metric and a.part != "valid":
        raise ValueError("metric branch for vocal only")
    describe(a.part, a.name, cases(a.part), scene, ["b18_chain"] if a.metric else [])
