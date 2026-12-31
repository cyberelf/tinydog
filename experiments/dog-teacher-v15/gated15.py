"""Compare independently learned context/position scores under the same grouped folds."""

import argparse

from cross14 import change
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import report, save
from multiview15 import RES
from voicegate13 import COMPACT, LEAN, SCENE, estimate

REFERENCE = LEAN + ["b14_shape"]
PRESENCE = SCENE + ["max/" + k for k in COMPACT]
SETS = {
    "raw": ([], ["b15_plain"]),
    "center": ([], ["b15_center"]),
    "mean": ([], ["b15_double"]),
    "positions": ([], ["b15_plain", "b15_center"]),
    "averages": ([], ["b15_mix"]),
    "augmented": ([], ["b15_add"]),
    "features": ([], ["b15_add", "b15_detail"]),
    "perch": (["v15_sv_perch"], ["b15_sv_perch"]),
    "linear": (["v15_sv_atst", "v15_sv_passt"], ["b15_sv_atst", "b15_sv_passt"]),
    "altered": ([], ["b15_salient", "b15_total"]),
    "speech": ([], ["b14_wav"]),
}


def compare(name, variants):
    y = truth("valid")
    g, st = boundaries("valid")
    dist, gap = gaps(refs("valid"), g, st)
    intro = {}
    for k in variants:
        s, t = SETS[k]
        intro[k] = (s, t)

    def total(i):
        return list(dict.fromkeys(r for pair in intro.values() for r in pair[i]))

    tasks = (
        {"reference": ([], []), **intro, "joint": (total(0), total(1))}
        if len(intro) > 1
        else {"reference": ([], []), **intro}
    )
    out = {}
    for label, (scene, local) in tasks.items():
        bank = {}
        opts = estimate(PRESENCE + scene, REFERENCE + local, capture=bank)
        if label == "reference":
            ref = bank["conditional_soft"].mean(0) >= 0
        for k, q in opts.items():
            s = bank[k].mean(0)
            yp = s >= 0
            assert report(y, yp) == q["estimate"]["oof"]
            out[label + "_" + k] = q | dict(
                change=change(y, ref, yp),
                short_fn=int((~yp & y & (dist <= 0.35)).sum()),
                close_fp=int((yp & ~y & (gap <= 0.5)).sum()),
            )
        for k in dict.fromkeys(
            ["conditional_soft", max(opts, key=lambda q: opts[q]["value"])]
        ):
            op = out[label + "_" + k]
            a = op["estimate"]["oof"]
            v = op["change"]
            print(
                label,
                k,
                round(a["precision"] * 100, 2),
                round(a["recall"] * 100, 2),
                round(a["f1"] * 100, 2),
                a["fp"],
                a["fn"],
                "fixed",
                v["fixed_fp"] + v["fixed_fn"],
                "new",
                v["incorrect_fp"] + v["incorrect_fn"],
                flush=True,
            )
    order = sorted(out, key=lambda k: -out[k]["value"])
    eligible = [k for k in order if out[k]["value"] >= out[order[0]]["value"] - 0.00055]
    best = min(
        eligible, key=lambda k: sum(len(out[k]["rule"][v]) for v in ("local", "scene"))
    )
    print("primary", best, out[best]["estimate"]["oof"], flush=True)
    save(dict(primary=best, order=order, options=out), RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("variants", choices=SETS, nargs="+")
    a = ap.parse_args()
    compare(a.name, a.variants)
