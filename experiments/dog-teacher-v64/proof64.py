"""Reference inputs are synthetic only. See model64.py --reference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from learning import save
from metal64 import Network
from model64 import RES, load, prompts, signals


def compare(half, assets):
    import mlx.core as mx

    mx.set_cache_limit(300 * 1024 * 1024)
    x = signals()
    ref = np.load("reference64.npz")
    net = Network(*load(assets), prompts(assets), half)
    pred = net.predict(x, True)
    report = {}
    good = True
    for i, k in enumerate(("beats", "audio", "time", "clip")):
        t = ref["arr_" + str(i)]
        y = pred[i]
        delta = np.abs(y - t)
        rel = float(np.linalg.norm(delta) / np.linalg.norm(t))
        r = dict(relative=rel, absolute_max=float(delta.max()), avg=float(delta.mean()))
        if not np.isfinite(y).all() or rel > (0.025 if half else 0.0002):
            good = False
        report[k] = r
        print(half, k, r, flush=True)
    if not good:
        raise ValueError("reference disagreement")
    single = net.predict(x[:1])
    difference = max(
        float(np.abs(u - v[:1]).max()) for u, v in zip(single, pred[-2:], strict=True)
    )
    print("batch maximum", difference, flush=True)
    if difference > (0.2 if half else 0.003):
        raise ValueError("batch")
    report["batch"] = difference
    save(report, RES / ("half64.json" if half else "float64.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--half", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    compare(a.half, a.assets)
