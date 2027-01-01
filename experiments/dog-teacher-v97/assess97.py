"""Evaluate temporal classifiers on the unmodified overlapping window grid."""

import argparse
import json

import numpy as np
from data86 import get
from eval91 import dev, score
from fit12 import boundaries
from grade92 import calibrate, folds
from learning import save
from lock72 import TAG
from sklearn.metrics import average_precision_score
from train97 import DEFAULT, SEEDS
from tune78 import cuts


def unpack(q, cfg, key):
    g, _ = boundaries(q.part)
    output = []
    for seed in SEEDS:
        with np.load(cfg.cache / f"{key}_{seed}_{q.part}.npz") as f:
            w = f["windows"][q.mask[g]]
            c = f["scene"][q.mask]
        if w.shape != (len(q.file), 3) or len(c) != len(q.label):
            raise ValueError("window mapping")
        output.append((w, c))
    return tuple(np.mean(v, 0, dtype="d") for v in zip(*output, strict=True))


def combine(a, s):
    direct, peak, maximum = a.T
    z = 0.56 * direct + 0.25 * peak + 0.19 * maximum
    return {"direct": direct, "frame": peak, "union": maximum, "joint": z}


def fuse(base, idx, z, scene):
    t = z.clip(-5, 5)
    c = scene[idx].clip(-6, 6)
    agree = t * c > 0
    counts = np.bincount(idx)
    top = np.maximum.reduceat(base, counts.cumsum() - counts)[idx]
    high = np.maximum.reduceat(t, counts.cumsum() - counts)[idx]
    p = t - high
    # The timing contrast cannot raise a whole uniformly negative clip on its own.
    shift = 0.24 * ((p + 0.8).clip(-4, 1.5))
    trim = np.where((high > 0.5) & (top > 0.5), shift, 0)
    return dict(
        single=z,
        light=base + 0.12 * t,
        normal=base + 0.27 * t,
        large=base + 0.55 * t,
        file=base + 0.18 * c,
        combined=base + 0.22 * t + 0.10 * c,
        confirm=base + 0.24 * t * agree,
        edge=base + 0.25 * t * (top > 1),
        uncertain=base + 0.20 * c * (top < 1) * agree,
        relative=base + trim,
        fallback=base + np.where(top < 1, 0.16 * t + 0.09 * c, 0.19 * t),
    )


def compare(q, cv, sources, cfg, title):
    p = q.part
    n = np.bincount(q.file)
    st = n.cumsum() - n
    values = {key: unpack(q, cfg, key) for key in sources}
    if len(values) > 1:
        values["mean"] = tuple(
            np.mean(v, 0) for v in zip(*values.values(), strict=True)
        )
    out = {"anchor": score(q, q.anchor)}
    info = {}
    reference = {}
    if q.y is None:
        reference = json.loads(
            (cfg.results / f"{title}_cal_calibration.json").read_text()
        )
    raw = {}
    for family, (data, whole) in values.items():
        for k, x in combine(data, whole).items():
            name = family + "_" + k
            clip = 0.65 * whole + 0.35 * np.maximum.reduceat(x, st)
            fitted = reference[name]["cuts"] if q.y is None else None
            z, s, params = calibrate(q, x, clip, cv, fitted)
            raw[name] = z
            raw["scene_" + name] = s
            info[name] = dict(
                cuts=params, clip_ap=float(average_precision_score(q.label, clip))
            )
            if q.y is not None:
                info[name].update(
                    window_ap=float(average_precision_score(q.y, x)),
                    full=[cuts(q.y, x)["balance"], cuts(q.label, clip)["balance"]],
                )
            for r, t in fuse(q.anchor, q.file, z, s).items():
                out[name + "_" + r] = score(q, t)
    np.savez(cfg.cache / f"{title}_{p}_held.npz", **raw)
    save(out, cfg.results / f"{title}_{p}_metrics.json")
    save(info, cfg.results / f"{title}_{p}_calibration.json")
    for k, v in out.items():
        if k == "anchor" or k.endswith(
            ("_joint_single", "_joint_normal", "_joint_combined")
        ):
            a = v.get("windows", v["files"])
            print(p, k, a["tp"], a["fp"], a["fn"], v["empty_fp"], flush=True)


def run(keys, parts, title, cfg=DEFAULT):
    if not all(k in cfg.recipe for k in keys) or len(keys) != len(set(keys)):
        raise ValueError("unknown model")
    other = {TAG if a.title == "history" else a.title: a.fold for a in get()}
    for q in dev():
        if q.part not in parts:
            continue
        cv = folds(q.part, other)
        compare(q, cv, keys, cfg, title)


def main(cfg=DEFAULT):
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=cfg.recipe)
    p.add_argument(
        "--parts", nargs="+", choices=["cal", "weak", "valid", TAG], required=True
    )
    p.add_argument("--title", required=True)
    a = p.parse_args()
    if not a.title.isalnum():
        raise ValueError("tag")
    run(a.models, a.parts, a.title, cfg)


if __name__ == "__main__":
    main()
