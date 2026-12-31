"""Freeze two filters, networks and comparison policies without reading historical test results."""

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from extract import features, score
from legacy import OLD, reference
from pulse import enhanced
from support import FRONT, MODES, labels, tflite, utc
from train import DEV, carry, first, summary


def gate(k, kind):
    cfg = loadjson(ROOT / "models" / (kind + ".json"))
    x = enhanced(k, cfg) if "frame" in cfg else features(k, kind.split("_")[0])
    z = score(x, np.array(cfg["trees"], "u1"), cfg["depth"])
    return carry(z, cfg["margin"], first(k))


def metrics(p, y):
    tp = int((p & y).sum())
    return [
        tp / max(1, int(p.sum())),
        tp / int(y.sum()),
        2 * tp / int(p.sum() + y.sum()),
    ]


def blend(nn, g, alpha):
    return nn * 32 + g * alpha


def pick(nn, g, allow, baseline, weights):
    y = np.concatenate([labels(k) for k in DEV])
    dev = np.arange(len(y)) < len(labels("valid"))
    best = None
    for a in weights:
        scores = blend(nn, g, a)
        chosen = np.flatnonzero(allow)
        indices = chosen[np.argsort(-scores[chosen])]
        q = scores[indices]
        ends = np.r_[q[1:] != q[:-1], True]
        ok = ends.copy()
        utility = 0
        for weight, scope in zip((0.6, 0.4), (dev, ~dev)):
            mask = scope[indices]
            positive = y & scope
            tp = np.cumsum(positive[indices])
            utility = utility + weight * 2 * tp / (positive.sum() + np.cumsum(mask))
            if baseline is not None:
                ok &= tp >= (positive & baseline).sum() - 0.01 * positive.sum()
        assert ok.any()
        j = int(np.argmax(np.where(ok, utility, -1)))
        if best is None or best["objective"] < utility[j]:
            bit = (scores >= q[j]) & allow
            best = {
                "alpha32": int(a),
                "cut32": int(q[j]),
                "objective": float(utility[j]),
                "valid": metrics(bit[dev], y[dev]),
                "cal": metrics(bit[~dev], y[~dev]),
            }
    return best


def select():
    assert not (ROOT / "selection.json").exists()
    ref = {k: reference(k) for k in DEV}
    z = {kind: {k: gate(k, kind) for k in DEV} for kind in [*FRONT, "mel_first"]}
    z.update({"h2_" + tag: {k: ref[k][tag] for k in DEV} for tag in OLD})
    gates = {key: summary(v) for key, v in z.items()}
    for tag in FRONT:
        assert gates[tag] == loadjson(ROOT / "models" / (tag + ".json"))["deploy"]
    nets = loadjson(ROOT / "models/networks.json")
    for mode in MODES:
        dev = {k: dict(np.load(k + "." + mode + ".npz")) for k in DEV}
        nn = np.concatenate([dev[k]["z"] for k in DEV])
        all_on = np.ones(len(nn), bool)
        cfg = nets[mode]
        if mode == "adapted":
            fit = pick(nn, nn, all_on, None, [0])
            cfg["cutq"] = int(fit["cut32"] // 32)
            cfg["cut"] = (cfg["cutq"] / 20 - cfg["output"][1]) * cfg["output"][0]
            base = nn >= cfg["cutq"]
        else:
            base = np.concatenate([dev[k]["base"] for k in DEV])
        cfg["tuned"] = pick(nn, nn, all_on, base, [0])
        for kind in FRONT:
            g = np.concatenate([z[kind][k] for k in DEV])
            use = g >= gates[kind]["990"]["cut"]
            alpha = [0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
            cfg[kind] = {
                "recut": pick(nn, g, use, base, [0]),
                "fused": pick(nn, g, use, base, alpha),
                "fused_all": pick(nn, g, all_on, base, alpha),
            }
        print(
            mode,
            "original",
            metrics(base, np.concatenate([labels(k) for k in DEV])),
            "tuned",
            cfg["tuned"],
            "mel",
            cfg["mel"]["fused"],
        )
    paths = [
        ROOT / "protocol.json",
        ROOT / "training_extension.json",
        *sorted((ROOT / "models").glob("*")),
        ROOT / "src/gate_features.h",
        ROOT / "src/frontend.hpp",
        *[tflite(m) for m in MODES],
        *[
            R / (p + ".json")
            for p in (
                "mel_first_search",
                "raw_search",
                "pulse_search",
                "adaptation",
                "audit",
            )
        ],
    ]
    dump(
        ROOT / "selection.json",
        {
            "frozen_utc": utc(),
            "primary": ["accuracy", "mel", 990, "fixed"],
            "gates": gates,
            "networks": nets,
            "hashes": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        },
        True,
    )


if __name__ == "__main__":
    select()
