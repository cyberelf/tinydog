"""Compare V13 clip and temporal experts without consulting historical benchmark labels.
All combinations are fitted on training-only model outputs, never in-sample training
predictions for the downstream labels. The two sets of folds are by recording.
"""

import argparse

import numpy as np
from factor12 import CATS, FILE, TIME, adjust, fit, scores, threshold
from fit12 import boundaries, load
from gate11 import split
from learn13 import RES, truth
from learning import report, save
from probe13 import direct

SCENES = {
    "bio": [
        "s13_res",
        "s13_eat",
        "s13_pair",
        "s13_paircat",
        "s13_eco",
        "s13_animal",
        "s13_aves",
        "sv13_eat_dog",
        "sv13_eat_cat",
        "sv13_aud_dog",
        "sv13_aud_cat",
    ],
    "clip": [
        "tag13_eat",
        "tag13_aves",
        "s13_eco",
        "s13_aves",
        "s13_res",
        "sv13_eat_dog",
    ],
    "new": ["s13_back", "s13_duration", "s13_bgcat", "sv13_ssl_dog", "sv13_ssl_cat"],
    "extended": ["s13_hybrid", "s13_hycat", "sv13_hybrid_dog", "sv13_hybrid_cat"],
}
TIMES = {
    "views": ["w13_res", "w13_paired", "w13_aves", "w13_eat", "w13_pair", "a13_home"],
    "labels": [
        "w13_only_soft",
        "w13_only_wide",
        "w13_only_recover",
        "w13_room_wide",
        "w13_room_soft",
        "w13_only_clip",
    ],
    "broad": [
        "w13_near_plain",
        "w13_near_soft",
        "w13_near_wide",
        "w13_focus_plain",
        "w13_focus_soft",
        "w13_patch",
    ],
    "new": [
        "w13_back_near",
        "w13_back_event",
        "w13_back_core",
        "w13_back_edge",
        "w13_back_focus",
    ],
    "extended": ["w13_zoo", "w13_hybrid"],
}


def negative(k):
    return k in CATS or k.endswith("cat") or k == "s13_animal"


def collect(p, names):
    v = []
    for k in names:
        if k.startswith("tag13_"):
            raw = direct(p, k)
        else:
            raw = load(p, k)
        if raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError((p, k))
        v.append(-raw if negative(k) else raw)
    return np.column_stack(v).clip(-7.0, 7.0).astype("d")


def prior(keys, role):
    if role == "clip":
        w = np.array([0.0 if negative(k) else 1.0 for k in keys])
    else:
        w = np.array(
            [1.55 if k in ("w12_aux", "w12_all", "w12_strict") else 0.85 for k in keys]
        )
    return w / w.sum()


def compact(keys, weights):
    s = [(k, v) for k, v in zip(keys, weights[1:], strict=True) if abs(v) > 1.0e-9]
    return [k for k, v in s], [float(weights[0]), *[float(v) for k, v in s]]


def rating(cal, weak, neg):
    return (
        0.5 * min(cal["precision"], cal["recall"])
        + 0.5 * cal["f1"]
        + 0.08 * weak["f1"]
        - 0.27 * max(0, 0.98 - weak["recall"])
        - 0.00012 * neg
    )


def infer(p, r):
    g = boundaries(p)[0]
    a = scores(collect(p, r["scene"]), r["file"])
    b = scores(collect(p, r["local"]), r["window"])
    return adjust(b, a[g], r["style"]) - r["cut"]


def fold_data():
    ps = ("cal", "weak")
    cy, wy = [truth(p, "dog") for p in ps]
    y = truth("cal")
    g, st = boundaries("cal")
    h, ss = boundaries("weak")
    return (cy, wy, y, g, h, ss, split(cy), split(wy))


def evaluate(scene, local, fields, capture=None):
    cy, wy, y, g, h, ss, fc, fw = fields
    ac, aw = [collect(p, scene) for p in ("cal", "weak")]
    lc, lw = [collect(p, local) for p in ("cal", "weak")]
    a = np.row_stack([ac, aw])
    label = np.r_[cy, wy]
    bank = {}
    using = {}
    for f in [*range(5), -1]:
        c, w = (fc != f), (fw != f)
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
                if f == -1:
                    v, b = compact(scene, beta)
                    n, q = compact(local, coeff)
                    using[k] = dict(
                        kind="factor13",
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
                    u[~c[g]] = z[~c[g]] - cut
                    r[~w[h]] = t[~w[h]] - cut
                    cuts.append(cut)
    if capture is not None:
        capture.update(bank)
    result = {}
    for k, (z, t, cuts) in bank.items():
        assert np.isfinite(z).all() and np.isfinite(t).all()
        c = report(y, z >= 0)
        w = report(wy, np.maximum.reduceat(t, ss) >= 0)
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


def unique(items):
    return list(dict.fromkeys(items))


def compare(name, sg, tg, extra_scene=(), extra_local=()):
    fields = fold_data()
    sf = unique(FILE + sum([SCENES[k] for k in sg], []) + list(extra_scene))
    tm = unique(TIME + sum([TIMES[k] for k in tg], []) + list(extra_local))
    cases = {
        "base": (FILE, TIME),
        "scene": (sf, TIME),
        "timing": (FILE, tm),
        "both": (sf, tm),
    }
    if "clip" in sg:
        cases["limited"] = (FILE + SCENES["clip"], tm)
    if "labels" in tg:
        cases["robust"] = (sf, TIME + TIMES["labels"])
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
    ap.add_argument("--scene", nargs="+", default=["bio", "clip"], choices=SCENES)
    ap.add_argument("--local", nargs="+", default=["views", "labels"], choices=TIMES)
    a = ap.parse_args()
    compare(a.name, a.scene, a.local)
