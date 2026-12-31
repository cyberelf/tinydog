"""Exploratory post-lock assessments. No changes to the single-window models."""

import json
from itertools import combinations

import numpy as np
from audio_data import ROOT, R, read
from evaluate import detect, intervals
from temporal import PROFILES, delayed


def triples(groups, b, z, gate):
    stats = []
    for dog in np.unique(groups):
        ix = np.where(groups == dog)[0]
        assert len(ix) >= 3 and len(set(b[ix])) == 1
        idx = np.asarray(list(combinations(ix, 3)))
        ok = gate[idx].all(1)
        # All combinations of three different recordings are equally likely within a dog.
        top = np.argsort(-z[idx].sum(1), axis=1, kind="stable")[:, :2]
        hit = top == b[ix[0]]
        stats.append(
            [
                len(idx),
                hit[:, 0].mean(),
                hit.any(1).mean(),
                ok.mean(),
                (hit[:, 0] & ok).mean(),
                (hit.any(1) & ok).mean(),
            ]
        )
    v = np.asarray(stats)
    boot = np.random.default_rng(610).choice(v[:, 1], size=(4000, len(v))).mean(1)
    return dict(
        dogs=len(v),
        triples=int(v[:, 0].sum()),
        top1=float(v[:, 1].mean()),
        top2=float(v[:, 2].mean()),
        coverage=float(v[:, 3].mean()),
        gated1=float(v[:, 4].mean()),
        gated2=float(v[:, 5].mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def run():
    a = np.load(R / "predictions.npz")
    paths = np.array(
        [
            r["path"]
            for r in read("windows.csv")
            if r["split"] == "-1" and r["breed"] == "-1"
        ]
    )
    temporal = json.loads((R / "temporal.json").read_text())
    perf = json.loads((R / "metrics.json").read_text())["profiles"]
    result = {}
    for key in ["nano", *PROFILES]:
        gate = a[key + "_score"] >= perf[key]["detection"]["threshold"]
        w = {}
        for name, idx in [
            ("original", slice(0, 640)),
            ("supplement", slice(4134, None)),
        ]:
            w[name] = triples(
                a["group"][idx], a["b"][idx], a[key + "_logits"][idx], gate[idx]
            )
        if key in PROFILES:
            spec = json.loads((ROOT / PROFILES[key]).read_text())
            name = next(n for n, v in spec["models"].items() if v["kind"] == "frame")
            scale, zero = spec["models"][name]["output"]
            d = slice(640, 4134)
            z = (a[name][d].astype("f") - zero) * scale
            config = temporal[key]["selected"]
            s = delayed(z, paths, config["alpha"])
            th = config["threshold"]
            w["delayed"] = detect(s, th, a["y"])
            w["delayed_ci"] = intervals(
                a["group"][d],
                (a["nano_score"][d] >= perf["nano"]["detection"]["threshold"], a["y"]),
                (s >= th, a["y"]),
                "detect",
            )
        result[key] = w
        print(key, w["original"], w.get("delayed"))
    (R / "multiclip.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
