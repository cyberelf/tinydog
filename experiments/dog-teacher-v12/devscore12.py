"""Compare families of file gates and window models with source-held-out calibration.

No thresholding on benchmark annotations. Weak positives never become
window-level labels. The secondary weight for weak negatives only estimates
the false-alarm burden at a similar number of positive recordings.
"""

import argparse

import numpy as np
from fit12 import RES, boundaries, lab, load
from gate11 import gridscore, smooth, split
from learning import report, save, training_truth

SCENES = {
    "old": {"scene_mobile_curated": 0.25, "scene_full_curated": 0.75},
    "wide": {"s12_tag": 0.5, "s12_ced": 0.5},
    "linear": {"lin12_dogs": 0.65, "s12_ced": 0.35},
    "opposed": {
        "s12_tag": 0.4,
        "s12_ced": 0.35,
        "lin12_dogs": 0.25,
        "s12_cat": -0.17,
        "lin12_cats": -0.13,
    },
    "diverse": {
        "scene_full_curated": 0.25,
        "s12_ced": 0.4,
        "s12_tag": 0.15,
        "lin12_dogs": 0.2,
    },
}
LOCAL = {
    "context": {
        "extend_room": 0.22,
        "context_room": 0.13,
        "context_extra": 0.15,
        "full_near": 0.5,
    },
    "strong": {
        "w12_ced": 0.35,
        "w12_expanded": 0.15,
        "extend_room": 0.25,
        "w12_edge": 0.25,
    },
    "inside": {"full_conditional": 0.5, "w12_edge": 0.25, "join12_room": 0.25},
    "nested": {"join12_room": 0.5, "full_near": 0.25, "w12_ced": 0.25},
    "hard": {"w12_focus": 0.6, "w12_ced": 0.4},
    "boundary": {
        "join12_room": 0.35,
        "w12_edge": 0.30,
        "extend_room": 0.20,
        "full_conditional": 0.15,
    },
}
NEWFILE = {
    "zoo": {"s12_wild": 0.4, "s12_ced": 0.3, "lin12_dogs_plus": 0.3},
    "cross": {
        "s12_wild": 0.35,
        "s12_ced": 0.3,
        "s12_aux": 0.15,
        "lin12_dogs": 0.20,
        "s12_kitty": -0.15,
    },
    "dual": {
        "s12_wild": 0.25,
        "s12_tag": 0.25,
        "lin12_dogs": 0.25,
        "lin12_dogs_plus": 0.25,
    },
}
NEWWIN = {
    "animal": {"w12_all": 0.50, "w12_strict": 0.25, "w12_aux": 0.25},
    "near": {"w12_near": 0.40, "w12_ced": 0.20, "w12_all": 0.15, "full_near": 0.25},
    "event": {
        "w12_event": 0.45,
        "w12_near": 0.25,
        "join12_room": 0.15,
        "w12_ced": 0.15,
    },
    "veto": {"w12_veto": 0.55, "w12_ced": 0.25, "extend_room": 0.20},
}
GRID = np.round(np.arange(-2.5, 2.501, 0.05), 5)


def mix(p, weights):
    return np.sum([a * load(p, k).astype("d") for k, a in weights.items()], axis=0)


def adjust(z, gate, style):
    if style == "local":
        return z
    if style == "soft":
        return z + 1.2 * np.minimum(gate - 0.6, 0)
    if style == "hard":
        return np.where(gate >= 0, z, -25.0)
    if style == "cat":
        return np.minimum(z, gate * 1.8 + 0.5)
    if style == "boost":
        return 0.90 * z + 0.28 * np.clip(gate, -5.0, 2.5)
    if style == "enhance":
        return 0.93 * z + 0.62 * np.clip(gate + 0.6, -5.0, 1.1)
    raise ValueError(style)


def infer(p, c):
    g = boundaries(p)[0]
    gate = mix(p, c["scene"]) - c["scene_cut"]
    z = mix(p, c["local"])
    return adjust(z, gate[g], c["style"]) - c["cut"]


def errors(y, z, n):
    v = report(y, z >= 0)
    v["negative_windows"] = int(((z >= 0) & n).sum())
    return v


def show(key, d):
    records = d["cal"], d["weak"]
    line = []
    for x in records:
        line.extend(
            [f"{100 * x[m]:.2f}" for m in ("precision", "recall", "f1")]
            + [str(x["negative_windows"])]
        )
    print(key, f"{d['value']:.4f}", *line, flush=True)


def gate_cut(z, w, y, u):
    grid = np.arange(-60, 61) * 0.07
    # Separate source proportions. Weight the larger weak cohort by nominal positive count.
    a, b = gridscore(z, y, grid), gridscore(w, u, grid)
    score = 0.35 * a + 0.65 * b
    return float(grid[3 + smooth(score).argmax()])


def window_cut(z, y):
    return float(GRID[3 + smooth(gridscore(z, y, GRID)).argmax()])


def rank(a, b):
    # The primary objective uses measured P and R on strong validation labels.
    # Penalize over-triggering on weakly labeled negatives but do not invent
    # positive window times. Measure clip recall separately as a constraint.
    objective = 0.35 * min(a["precision"], a["recall"]) + 0.65 * a["f1"]
    return (
        objective - 0.00019 * b["negative_windows"] - 0.4 * max(0, 0.975 - b["recall"])
    )


def validate(scenes, local, fn, extras=None):
    cy = lab("cal", "dog")
    wy = lab("weak", "dog")
    y = training_truth("cal")
    g, t = boundaries("cal")
    h, s = boundaries("weak")
    assert np.array_equal(np.maximum.reduceat(y, t), cy)
    cf, wf = split(cy), split(wy)
    folds = [(cf != k, wf != k) for k in range(5)]
    out = {}
    summary = {}
    for label, u in scenes.items():
        a, b = mix("cal", u), mix("weak", u)
        i, j = np.zeros_like(a), np.zeros_like(b)
        cuts = []
        for cm, wm in folds:
            shift = gate_cut(a[cm], b[wm], cy[cm], wy[wm])
            cuts.append(shift)
            i[~cm] = a[~cm] - shift
            j[~wm] = b[~wm] - shift
        summary[label] = dict(
            cal=report(cy, i >= 0),
            weak=report(wy, j >= 0),
            folds=cuts,
            refit=gate_cut(a, b, cy, wy),
        )
        print(
            "gate",
            label,
            round(summary[label]["refit"], 3),
            *[
                str(r["tp"]) + "/" + str(r["fp"]) + "/" + str(r["fn"])
                for r in (summary[label]["cal"], summary[label]["weak"])
            ],
            flush=True,
        )
    ls = {k: [mix(p, v) for p in ("cal", "weak")] for k, v in local.items()}
    for label, u in scenes.items():
        a, b = mix("cal", u), mix("weak", u)
        for name, val in local.items():
            for style in (["local"] if label == "old" else []) + [
                "soft",
                "hard",
                "boost",
                "enhance",
            ]:
                cut_list = []
                x, w = ls[name]
                tz, tw = np.full_like(x, np.nan), np.full_like(w, np.nan)
                for ix, (cm, wm) in enumerate(folds):
                    shift = summary[label]["folds"][ix]
                    loc = adjust(x, a[g] - shift, style)
                    cut = window_cut(loc[cm[g]], y[cm[g]])
                    cut_list.append(cut)
                    tz[~cm[g]] = loc[~cm[g]] - cut
                    tw[~wm[h]] = adjust(w, b[h] - shift, style)[~wm[h]] - cut
                assert np.isfinite(tz).all() and np.isfinite(tw).all()
                am = errors(y, tz, ~cy[g])
                bm = report(wy, np.maximum.reduceat(tw, s) >= 0)
                bm["negative_windows"] = int(((tw >= 0) & ~wy[h]).sum())
                shift = summary[label]["refit"]
                cut = window_cut(adjust(x, a[g] - shift, style), y)
                key = label + "_" + name + "_" + style
                out[key] = dict(
                    value=rank(am, bm),
                    cal=am,
                    weak=bm,
                    thresholds=cut_list,
                    rule=dict(
                        scene=u, local=val, style=style, scene_cut=shift, cut=cut
                    ),
                )
    ranked = sorted(out, key=lambda k: -out[k]["value"])
    for k in ranked[:10]:
        show(k, out[k])
    save(
        dict(primary=ranked[0], gates=summary, order=ranked, rules=out),
        RES / (fn + ".json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plus", action="store_true")
    args = p.parse_args()
    if args.plus:
        validate(SCENES | NEWFILE, LOCAL | NEWWIN, "gate12")
    else:
        validate(SCENES, LOCAL, "before12")
