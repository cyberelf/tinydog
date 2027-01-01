"""Verify full checkpoint inference against the original implementation before use."""

import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from asset93 import MODELS, RES, STORE, WEIGHTS, check
from audio93 import Audio, checkpoint, prepared
from prompts93 import PROMPTS

TAPS = (7, 14, 21, 28)
LOCAL = Path("local93")
LIMITS = dict(full=(0.001, 0.005, 0.05), mixed=(0.015, 0.035, 0.25))


def queries():
    with np.load(MODELS / "text93.npz") as f:
        if tuple(f["queries"]) != PROMPTS or f["source"].item() != WEIGHTS[-1]:
            raise ValueError("prompts or weights")
        return f["vector"], float(f["scale"]), float(f["bias"])


def network(path, precision):
    return Audio(
        checkpoint(path),
        json.loads((STORE / "config.json").read_text())["audio_config"],
        precision=precision,
    )


def relative(x, y):
    if not np.isfinite(x).all() or x.shape != y.shape:
        raise ValueError("shape or numerical failure")
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def run():
    path = check()
    refs = json.loads((RES / "ref93.json").read_text())
    mat, a, b = queries()
    report = {"checkpoint": WEIGHTS[-1], "thresholds": LIMITS, "selected": None}
    t = time.time()
    for mode, (rel_tol, mean_tol, max_tol) in LIMITS.items():
        mx.set_cache_limit(384 * 1024**2)
        net = network(path, mode)
        print(mode, "loaded", round(time.time() - t, 3), flush=True)
        rows = []
        for i, ref in enumerate(refs["signals"]):
            start = time.time()
            with np.load(LOCAL / f"ref{i}.npz") as d:
                pcm = prepared(d["pcm"])[None, :]
                y, ctx = net.run(pcm, TAPS)
                if len(y[0]) != ref["frames"]:
                    raise ValueError("timeline")
                rel = {str(k): relative(ctx[k][0], d[f"layer{k}"]) for k in TAPS}
                rel["output"] = relative(y[0], d["output"])
                diff = np.abs((y[0] @ mat.T * a + b) - d["logits"])
                mean, peak = float(diff.mean()), float(diff.max())
                passed = (
                    max(rel.values()) < rel_tol and mean < mean_tol and peak < max_tol
                )
                row = dict(
                    length=ref["length"],
                    relative=rel,
                    mean_logit=mean,
                    max_logit=peak,
                    passed=passed,
                )
                print(mode, i, round(time.time() - start, 3), row, flush=True)
                rows.append(row)
        del net
        gc.collect()
        mx.clear_cache()
        report[mode] = rows
        if all(r["passed"] for r in rows):
            report["selected"] = mode
    (RES / "proof93.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(q["passed"] for q in report["full"]) or not report["selected"]:
        raise ValueError("full-precision matching failed")


if __name__ == "__main__":
    run()
