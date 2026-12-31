"""Select the household rule by grouped development calibration only.

Only strong labels score windows. Weak labels score whether an alarm occurred
somewhere within the clip. They are never repeated as positive window labels.
"""

import numpy as np
from cache11 import index
from combine11 import primary
from gate11 import (
    gate_data,
    gate_fit,
    gate_score,
    gridscore,
    scene_matrix,
    smooth,
    split,
)
from learning import ROOT, report, save
from tables11 import layout

ROOM = [
    "extend_room",
    "context_room",
    "context_extra",
    "full_near",
    "full_conditional",
    "balanced_room",
]
RULES = {
    "all_context": [0.45, 0.25, 0.30, 0, 0, 0],
    "conditional": [0, 0, 0, 0, 1, 0],
    "dual": [0.22, 0.13, 0.15, 0, 0.5, 0],
    "local": [0.22, 0.13, 0.15, 0.5, 0, 0],
    "compact": [0.35, 0, 0.25, 0, 0.20, 0.20],
}


def acoustic(part, members=ROOM):
    return np.column_stack([primary(part, k) for k in members])


def gate_config(style, shift):
    return {"style": style, "shift": shift, "weight_mobile": 0.25, "cut": -0.56}


def score_rule(x, s, g, w, style, shift):
    v = s[g] - shift
    z = x @ w
    if style == "open":
        return z
    if style == "veto":
        return np.where(v >= 0, z, -20.0)
    if style == "limited":
        return np.minimum(z, 1.6 * v + 0.4)
    if style == "soft":
        return z + 0.85 * np.minimum(v, 0)
    raise ValueError(style)


def apply_rule(part, cfg):
    g = layout(index(part)["files"])[0]
    x = acoustic(part, cfg["members"])
    s = gate_score(scene_matrix(part), cfg["scene"])
    return (
        score_rule(
            x, s, g, cfg["weights"], cfg["scene"]["style"], cfg["scene"]["shift"]
        )
        - cfg["cut"]
    )


def case_stats(y, pred, groups, official):
    q = np.maximum.reduceat(
        pred, np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    )
    a = report(y, q)
    a["alerts_in_negative_recordings"] = int((pred & ~y[groups]).sum())
    return a


def development():
    sc, sw, cy, wy, g, y = gate_data()
    wg = layout(index("weak")["files"])[0]
    x = acoustic("cal")
    xw = acoustic("weak")
    cf, wf = split(cy), split(wy)
    grid = np.arange(-70, 71) * 0.04
    cv = []
    for k in list(range(5)) + [-1]:
        if k >= 0:
            a, b = cf != k, wf != k
            f = gate_fit(sc[a], sw[b], cy[a], wy[b])
        else:
            a = np.ones_like(cy)
            b = np.ones_like(wy)
            f = gate_fit(sc, sw, cy, wy)
        cv.append((a, b, f, gate_score(sc, f), gate_score(sw, f)))
    assert np.all(np.stack([~a for a, b, *_ in cv[:-1]]).sum(0) == 1)
    assert np.all(np.stack([~b for a, b, *_ in cv[:-1]]).sum(0) == 1)
    results = {}
    for kind, w in RULES.items():
        for style, shift in [
            ("open", 0.0),
            ("veto", 0.0),
            ("veto", 0.6),
            ("limited", 1.0),
            ("soft", 0.5),
            ("soft", 1.0),
        ]:
            pv = np.full(len(g), np.nan)
            pw = np.full(len(wg), np.nan)
            cuts = []
            for i, (a, b, fit, fc, fw) in enumerate(cv):
                m = score_rule(x, fc, g, w, style, shift)
                n = score_rule(xw, fw, wg, w, style, shift)
                ref = a[g]
                value = smooth(gridscore(m[ref], y[ref], grid))
                cut = float(np.round(grid[value.argmax() + 3], 4))
                cuts.append(cut)
                if i == 5:
                    break
                pv[~ref] = m[~ref] - cut
                take = ~b[wg]
                pw[take] = n[take] - cut
            if not np.isfinite(pv).all() or not np.isfinite(pw).all():
                raise ValueError("missing held-out predictions")
            cal = report(y, pv >= 0)
            weak = case_stats(wy, pw >= 0, wg, True)
            # Do not use a file-level score to claim a window-level target.
            # Rank with the weakest window metric. Penalize high false alarm
            # counts or poor coverage on a second development population.
            reject = max(0, 0.95 - weak["recall"])
            obj = (
                0.5 * min(cal["precision"], cal["recall"])
                + 0.5 * cal["f1"]
                - 0.25 * reject
                - 0.00015 * weak["alerts_in_negative_recordings"]
            )
            tag = f"{kind}-{style}-{shift:.1f}"
            results[tag] = dict(
                objective=obj,
                cal=cal,
                weak=weak,
                cuts=cuts[:5],
                rule=dict(
                    members=ROOM,
                    weights=w,
                    scene=dict(**fit, style=style, shift=shift),
                    cut=cuts[-1],
                ),
            )
    order = sorted(results, key=lambda k: -results[k]["objective"])
    for k in order[:10]:
        a = results[k]
        print(
            k,
            round(a["objective"], 4),
            *[round(a["cal"][m] * 100, 2) for m in ["precision", "recall", "f1"]],
            a["weak"]["alerts_in_negative_recordings"],
            round(a["weak"]["recall"], 4),
            flush=True,
        )
    choice = dict(primary=order[0], candidates=results, order=order)
    save(choice, ROOT / "results" / "gate_research.json")
    return choice


if __name__ == "__main__":
    development()
