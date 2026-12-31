"""Leakage-screened recording-level cross-fitting for household detectors.
Never form a fold or tune a threshold using a recording excluded by clean14.
"""

import argparse

import numpy as np
from clean14 import usable
from factor12 import adjust, fit, scores, threshold
from factor13 import collect, compact, negative, rating, unique
from fit12 import boundaries
from gate11 import split
from learner14 import labels
from learning import report, save

from domain14 import RES


def both(k):
    return ["sv14_" + k + "_" + t for t in ("dog", "cat")]


FILE = "s14_tag s14_ced s14_wild s14_cat s14_eco s14_zoo tag13_eat tag13_aves".split()
TIME = "w14_aux w14_near w14_event".split()
SCENES = {
    k: both(k) for k in ("house", "bio", "houseyam", "domyam", "domeat", "domaves")
}
SCENES["home"] = ["s14_home_dog", "s14_home_cat"]
SCENES["weak"] = ["s14_weak_dog", "s14_weak_cat"]
SCENES["back"] = ["s14_duration"]
TIMES = {
    "full": ["w14_rm", "w14_all"],
    "back": ["w14_reliable", "w14_back"],
    "new": ["w14_mix", "w14_sim", "w14_synthetic"],
}


def prior(keys, role):
    if role == "clip":
        w = np.array([0.0 if negative(k) else 1.0 for k in keys])
    else:
        w = np.array(
            [1.55 if k in ("w14_aux", "w14_all", "w14_strict") else 0.85 for k in keys]
        )
    return w / w.sum()


def folds(p, y):
    use = usable(p)
    fc = np.full(len(y), -2, dtype=int)
    fc[use] = split(y[use])
    return fc


def fold_data(grouped=True):
    ps = ("cal", "weak")
    cy, wy = [labels(p, "dog") for p in ps]
    y = labels("cal")
    g, st = boundaries("cal")
    h, ss = boundaries("weak")
    from groups14 import merge

    x = folds("cal", cy), folds("weak", wy)
    if grouped:
        x = merge(*x)
    return (cy, wy, y, g, h, ss, *x)


def evaluate(scene, local, fields, capture=None, callback=None):
    cy, wy, y, g, h, ss, fc, fw = fields
    ac, aw = [collect(p, scene) for p in ("cal", "weak")]
    lc, lw = [collect(p, local) for p in ("cal", "weak")]
    a = np.row_stack([ac, aw])
    label = np.r_[cy, wy]
    bank = {}
    using = {}
    clean_c, clean_w = fc >= 0, fw >= 0
    for f in [*range(5), -1]:
        c, w = (fc != f) & clean_c, (fw != f) & clean_w
        ix = np.r_[c, w]
        sw = np.r_[np.full(len(cy), 1.15), np.ones(len(wy))]
        beta = fit(a[ix], label[ix], sw[ix], prior(scene, "clip"), 0.005)
        ca, wa = scores(ac, beta), scores(aw, beta)
        for mode, weight in (("conditional", 0.0), ("near", 0.08)):
            scale = np.where(cy[g], 1.0, weight)
            j = c[g] & (scale > 0)
            coeff = fit(lc[j], y[j], scale[j], prior(local, "window"), 0.007)
            cs, ws = scores(lc, coeff), scores(lw, coeff)
            for style in ("bounded", "guard", "joint", "soft", "blend"):
                k = mode + "_" + style
                z, t = adjust(cs, ca[g], style), adjust(ws, wa[h], style)
                peak = np.maximum.reduceat(t, ss)
                cut = threshold(z[c[g]], y[c[g]], peak[w], wy[w], t[(w & ~wy)[h]])
                if callback is not None:
                    callback(f, k, z - cut, t - cut, c, w)
                if f == -1:
                    v, b = compact(scene, beta)
                    n, q = compact(local, coeff)
                    using[k] = dict(
                        kind="factor14",
                        style=style,
                        scene=v,
                        local=n,
                        file=b,
                        window=q,
                        cut=cut,
                    )
                else:
                    u, r, cuts = bank.setdefault(
                        k, (np.full_like(z, np.nan), np.full_like(t, np.nan), [])
                    )
                    u[(fc == f)[g]] = z[(fc == f)[g]] - cut
                    r[(fw == f)[h]] = t[(fw == f)[h]] - cut
                    cuts.append(cut)
    if capture is not None:
        capture.update(bank)
    result = {}
    for k, (z, t, cuts) in bank.items():
        assert np.array_equal(np.isfinite(z), clean_c[g]) and np.array_equal(
            np.isfinite(t), clean_w[h]
        )
        c = report(y[clean_c[g]], z[clean_c[g]] >= 0)
        w = report(wy[clean_w], np.maximum.reduceat(t, ss)[clean_w] >= 0)
        count = int(((t >= 0) & ~wy[h]).sum())
        result[k] = dict(
            cal=c,
            weak=w,
            negative_windows=count,
            rank=rating(c, w, count),
            cuts=cuts,
            rule=using[k],
        )
    return result


def compare(name, sg, tg, extra_scene=(), extra_local=(), grouped=True):
    fields = fold_data(grouped)
    sf = unique(FILE + sum([SCENES[k] for k in sg], []) + list(extra_scene))
    tm = unique(TIME + sum([TIMES[k] for k in tg], []) + list(extra_local))
    cases = {
        "base": (FILE, TIME),
        "scene": (sf, TIME),
        "timing": (FILE, tm),
        "both": (sf, tm),
    }
    cases = {
        k: (a, b)
        for i, (k, (a, b)) in enumerate(cases.items())
        if (a, b) not in list(cases.values())[:i]
    }
    results = {}
    for label, (scene, time) in cases.items():
        group = evaluate(scene, time, fields)
        results.update({label + "_" + k: v for k, v in group.items()})
        k = max(group, key=lambda k: group[k]["rank"])
        d = group[k]
        print(
            label,
            k,
            *["%.2f" % (100 * d["cal"][j]) for j in ("precision", "recall", "f1")],
            d["weak"]["fp"],
            d["weak"]["fn"],
            d["negative_windows"],
            round(d["rank"], 6),
            flush=True,
        )
    order = sorted(results, key=lambda k: -results[k]["rank"])
    options = [
        k for k in order if results[k]["rank"] >= results[order[0]]["rank"] - 0.00055
    ]
    primary = min(
        options,
        key=lambda k: sum(len(results[k]["rule"][u]) for u in ("scene", "local")),
    )
    print("primary", primary, results[primary]["cal"], flush=True)
    save(
        dict(
            primary=primary,
            linked_folds=grouped,
            rules=results,
            order=order,
            scene_inputs=sf,
            timing_inputs=tm,
        ),
        RES / (name + ".json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--scene", nargs="+", default=[], choices=SCENES)
    ap.add_argument("--local", nargs="+", default=[], choices=TIMES)
    ap.add_argument("--separate", action="store_true")
    a = ap.parse_args()
    compare(a.name, a.scene, a.local, grouped=not a.separate)
