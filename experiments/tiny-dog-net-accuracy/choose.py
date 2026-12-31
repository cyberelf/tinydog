"""Lock both ESP profiles using development folds and detector validation only."""

import itertools
import json
from pathlib import Path

import numpy as np
from audio_data import R
from detect import reduce_scores
from nets import binary, geometry, rates


def detector():
    candidates = json.loads(Path("detect_meta.json").read_text())
    d = np.load("detect.npz")
    valid = d["fold"] == 6
    paths = d["paths"][valid]
    y = d["y"][valid]
    for name, r in candidates.items():
        a = np.load("val_d_" + name + ".npy")
        z = reduce_scores(a)
        # Only past audio is available. The first window has no preceding sample.
        past = np.r_[z[0], z[:-1]]
        past[paths != np.roll(paths, 1)] = z[paths != np.roll(paths, 1)]
        results = []
        for weight in (0.0, 0.15, 0.3):
            threshold, metrics = binary(z * (1 - weight) + past * weight, y)
            results.append(
                dict(
                    weight=weight,
                    f1=float(metrics[0]),
                    precision=float(metrics[1]),
                    recall=float(metrics[2]),
                    threshold=threshold,
                )
            )
        r["history"] = results

    # Prefer a single short-window network for deployment; report smoothing separately.
    def pick(limit):
        keys = [k for k in candidates if candidates[k]["bytes"] <= limit]
        best = max(candidates[k]["f1"] for k in keys)
        return min(
            [k for k in keys if candidates[k]["f1"] >= best - 0.003],
            key=lambda k: (candidates[k]["bytes"], -candidates[k]["f1"]),
        )

    return candidates, pick(52 * 1024), pick(10 * 1024)


def choose():
    d = np.load("breed.npz")
    valid = d["fold"] >= 0
    y = d["b"][valid]
    fold = d["fold"][valid]
    cv = {}
    meta = {}
    for p in sorted(Path(".").glob("cv_*_191.npy")):
        name = p.stem.split("_")[1]
        a, mode, *_ = name.split("-")
        z = np.load(p)[valid]
        folds = [rates(z[fold == j], y[fold == j]).tolist() for j in range(5)]
        meta[name] = dict(folds=folds, pooled=rates(z, y).tolist())
        if "pitch" not in mode:
            cv[name] = z
    combos = []
    for n in range(1, 4):
        for subset in itertools.combinations(cv, n):
            cost = sum(geometry(name.split("-")[0])[-1] for name in subset)
            if cost > 5350000:
                continue
            p = rates(np.mean([cv[k] for k in subset], axis=0), y)
            combos.append(
                dict(
                    keys=subset,
                    macs=cost,
                    top1=p[0],
                    top2=p[1],
                    score=p[0] * 0.65 + p[1] * 0.35,
                )
            )
    combos.sort(key=lambda u: -u["score"])
    # Spend compute for accuracy; if the difference is <0.25 pp, keep the faster option.
    chosen = min(
        [c for c in combos if c["score"] >= combos[0]["score"] - 0.0025],
        key=lambda c: c["macs"],
    )
    compact = next(
        c
        for c in combos
        if len(c["keys"]) == 1 and c["keys"][0].startswith(("light-", "micro-"))
    )
    det, high, low = detector()
    info = dict(
        accuracy=dict(breed=chosen, detector=high),
        compact=dict(breed=compact, detector=low),
        detectors=det,
        breed_trials=meta,
        leading_combinations=combos[:10],
    )
    (R / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["accuracy"], info["compact"], flush=True)
    return info


if __name__ == "__main__":
    choose()
