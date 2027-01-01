"""Text prompt ranking, grouped validation calibration and transfer to weak clips."""

import argparse

import numpy as np
from data86 import get
from eval91 import dev, score
from fit12 import boundaries
from grade92 import calibrate, folds
from learning import save
from lock72 import TAG
from sklearn.metrics import average_precision_score
from time95 import RES, TEMP, score95
from tune78 import cuts


def merge(old, z, scene, groups):
    d = z.clip(-6, 6)
    s = scene[groups].clip(-5, 5)
    n = np.bincount(groups)
    st = n.cumsum() - n
    high = np.maximum.reduceat(old, st)[groups]
    w = high < 1.0
    same = np.where(d * s > 0, d, 0)
    return dict(
        single=z,
        low=old + 0.11 * d,
        normal=old + 0.25 * d,
        high=old + 0.55 * d,
        scene=old + 0.18 * s,
        combine=old + 0.18 * d + 0.11 * s,
        agree=old + 0.25 * same,
        weak_file=old + 0.25 * same * w,
        rescue=old + 0.23 * np.maximum(same, 0),
        reject=old + 0.23 * np.minimum(same, 0),
    )


def compressed(z, mask):
    if len(z) != len(mask):
        raise ValueError("size")
    return z[mask].astype("d")


def evaluate(parts):
    TEMP.mkdir(exist_ok=True, parents=True)
    other = {TAG if a.title == "history" else a.title: a.fold for a in get()}
    for q in dev():
        p = q.part
        if p not in parts:
            continue
        cv = folds(p, other)
        out = {"anchor": score(q, q.anchor)}
        info = {}
        m = q.mask[boundaries(p)[0]]
        n = np.bincount(q.file)
        st = n.cumsum() - n
        data = score95(p)
        raw = {}
        for k, row in data.items():
            z = compressed(row, m)
            # Whole-file cue is derived exclusively from the scored windows.
            scene = np.maximum.reduceat(z, st)
            origin = None
            if q.y is None:
                import json

                origin = json.loads((RES / "cal_thresholds95.json").read_text())[k][
                    "held_out"
                ]
            a, b, params = calibrate(q, z, scene, cv, origin)
            raw[k] = a
            raw["scene_" + k] = b
            info[k] = dict(
                held_out=params, clip_ap=float(average_precision_score(q.label, scene))
            )
            if q.y is not None:
                info[k].update(
                    window_ap=float(average_precision_score(q.y, z)),
                    full=[cuts(q.y, z)["balance"], cuts(q.label, scene)["balance"]],
                )
            for method, r in merge(q.anchor, a, b, q.file).items():
                out[k + "_" + method] = score(q, r)
        np.savez(TEMP / f"{p}.npz", **raw)
        save(info, RES / f"{p}_thresholds95.json")
        save(out, RES / f"{p}_metrics95.json")
        for k, v in out.items():
            if k == "anchor" or k.endswith(("_single", "_normal")):
                z = v.get("windows", v["files"])
                print(p, k, z["tp"], z["fp"], z["fn"], v["empty_fp"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal", "weak", TAG])
    evaluate(ap.parse_args().parts)
