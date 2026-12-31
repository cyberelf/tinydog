"""Fit thresholds and combinations on Barkopedia validation only."""

from datetime import UTC, datetime

import numpy as np
from audio4 import ROOT, E, M, R, digest, dump
from front5 import ENCODERS
from learn5 import quality
from metrics import curve, report
from model5 import pretrained, restore
from targets import refs

STYLES = ("plain", "fixed", "tune", "clean", "home")
NAMES = tuple(e + "_" + s for e in ENCODERS for s in STYLES) + ("joint",)


def combine(c, s):
    return sum(w * s[k] for k, w in c["weights"].items())


def options(z, y):
    cuts, p, r, _ = curve(z, y)
    out = {}
    for label, a, b in [("precision95", p, r), ("recall95", r, p)]:
        ids = np.flatnonzero(a >= 0.95)
        if not len(ids):
            continue
        j = ids[np.lexsort((a[ids], b[ids]))[-1]]
        t = (float(cuts[j]) + float(cuts[min(j + 1, len(cuts) - 1)])) / 2
        out[label] = report(z, y, t)
    return out


def study(scores, y, d):
    scale = {k: float(v.std()) for k, v in scores.items()}
    assert min(scale.values()) > 1.0e-4

    def build(n, fractions):
        weights = {k: v / scale[k] for k, v in fractions.items() if v > 0}
        obj = {
            "name": n,
            "weights": weights,
            "fractions": {k: v for k, v in fractions.items() if v > 0},
        }
        z = combine(obj, scores)
        ev = quality(z, y, d)
        obj["valid"] = ev
        obj["threshold"] = ev["threshold"]
        return obj

    def blend(p, mix):
        return {
            e + "_" + s: ae * f
            for e, ae in zip(ENCODERS, (p, 1 - p))
            for s, f in mix.items()
        }

    controls = {k: build(k, blend(0.5, {k: 1.0})) for k in STYLES}
    singles = {k: build(k, {k: 1.0}) for k in NAMES}
    pool = []
    for a in range(5):
        for b in range(5 - a):
            for p in (0, 0.25, 0.50, 0.75, 1.0):
                w = {"tune": a / 4, "clean": b / 4, "home": (4 - a - b) / 4}
                pool.append(build(f"t{a}c{b}h{4 - a - b}_a{int(100 * p)}", blend(p, w)))

    # Registration priority: achieve both target metrics, then robust validation score.
    def rank(c):
        m = c["valid"]
        return (m["balanced"] >= 0.95, m["quality"], m["balanced"])

    best_tuned = max(pool, key=rank)
    controls["tuned_mix"] = best_tuned
    for frac in (0.25, 0.50, 0.75):
        mix = {k: (1 - frac) * f for k, f in best_tuned["fractions"].items()}
        pool.append(build("joint_" + str(frac), {**mix, "joint": frac}))
    best = max(pool, key=rank)
    best["extra"] = options(combine(best, scores), y)
    return {"primary": best, "controls": controls, "singles": singles}, pool


def movement(name):
    model = restore(name)
    start = pretrained(model.enc)
    result = {}
    for part in ("attn", "mlp", "norm", "out"):
        params = {k: p for k, p in model.last.named_parameters() if k.startswith(part)}
        diff = sum(
            float((p.detach() - start[k]).square().sum()) for k, p in params.items()
        )
        total = sum(float(start[k].square().sum()) for k in params)
        result[part] = {
            "parameters": sum(p.numel() for p in params.values()),
            "relative_l2": (diff / total) ** 0.5,
        }
    assert all(
        (v["relative_l2"] > 0) == (name.split("_")[-1] not in ["plain", "fixed"])
        for v in result.values()
    )
    return result


def main():
    import torch

    torch.set_num_threads(4)
    y, d, _ = refs("valid")
    raw = {k: np.load(k + "_dev.npy") for k in NAMES}
    result, pool = study(raw, y, d)
    for k, c in list(result["controls"].items()) + [("primary", result["primary"])]:
        print(
            k,
            c["name"],
            [
                round(v * 100, 2)
                for v in [
                    c["valid"][n] for n in ("precision", "recall", "f1", "ap", "short")
                ]
            ],
            flush=True,
        )
    stats = {k: movement(k) for k in NAMES if k != "joint"}
    dump(R / "weight_changes.json", stats)
    dump(R / "search.json", pool)
    np.savez_compressed(R / "valid_scores.npz", **raw)
    files = [
        ROOT / "protocol.json",
        R / "prior.json",
        R / "valid_scores.npz",
        R / "search.json",
        R / "weight_changes.json",
        R / "audit.json",
        *sorted(E.glob("*")),
        *sorted(M.glob("*.safetensors")),
    ]
    result["files"] = {str(p.relative_to(ROOT)): digest(p) for p in files}
    result["frozen_utc"] = datetime.now(UTC).isoformat()
    dump(ROOT / "selection.json", result, True)
    print("frozen", result["frozen_utc"], flush=True)


if __name__ == "__main__":
    main()
