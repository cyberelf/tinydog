"""Synthetic input parity with the unmodified reference encoder, plus batch invariance."""

import gc
import time

import numpy as np
import torch
from asset85 import RES, verify
from learning import save
from listen85 import TAPS, WIDTH, Mel, Metal, Reference


def signals():
    rng = np.random.default_rng(8502)
    t = np.arange(160000) / 16000
    x = rng.normal(size=(2, len(t))) * 0.0018
    x[0] += (
        0.20
        * np.sin(2 * np.pi * (210 + 65 * t) * t)
        * np.exp(-(((t - 1.9) / 0.34) ** 2))
    )
    x[0, 67200:] = 0
    x[1, 4600:18880] += rng.normal(size=14280) * 0.10
    x[1, 140000:] += np.sin(t[140000:] * 2740) * 0.08
    return x.astype("f")


def compare():
    st = time.time()
    mel = Mel()
    x = signals()
    m = mel.encode(x)
    feat = mel.reference(x)
    peak = float((m - feat).abs().max())
    print("mel", peak, flush=True)
    if peak > 1.0e-4:
        raise ValueError("preprocessing")
    file = verify("audio")
    ref = Reference(file)
    z = ref.infer(feat)
    print("reference", z.shape, time.time() - st, flush=True)
    del ref
    gc.collect()
    report = dict(input_difference=peak)
    for mode in ("full", "mixed", "half"):
        net = Metal(file, mode)
        y = net.infer(m)
        alone = net.infer(m[:1])
        adj = float(np.linalg.norm(alone - y[:1]) / np.linalg.norm(y[:1]))
        data = {}
        for i, layer in enumerate(TAPS):
            s = slice(i * WIDTH, (i + 1) * WIDTH)
            d = y[:, :, s] - z[:, :, s]
            rel = float(np.linalg.norm(d) / np.linalg.norm(z[:, :, s]))
            data[layer] = dict(
                relative=rel,
                maximum=float(np.abs(d).max()),
                mean=float(np.abs(d).mean()),
            )
        good = np.isfinite(y).all() and np.isfinite(alone).all()
        good = good and max(adj, *(v["relative"] for v in data.values())) < (
            0.0003 if mode == "full" else 0.025
        )
        report[mode] = dict(batch=adj, layers=data, passed=bool(good))
        print(
            mode,
            "batch",
            adj,
            "relative",
            [round(v["relative"], 7) for v in data.values()],
            round(time.time() - st, 2),
            flush=True,
        )
        del net, y
        gc.collect()
    report["selected"] = "full"
    if not report[report["selected"]]["passed"]:
        raise ValueError("parity")
    save(report, RES / "proof85.json")


if __name__ == "__main__":
    torch.set_num_threads(3)
    compare()
