"""Single-window inference with the original ESP32 detection model. No breed models."""

from functools import lru_cache
from time import process_time_ns

import numpy as np
from audio4 import ROOT, digest, loadjson
from extract import features
from support import MODES, tflite


@lru_cache
def setup(mode):
    from inspect_model import runner

    return runner(tflite(mode))


def infer(mode, rows, keep=None):
    cfg = loadjson(ROOT / "models/networks.json")[mode]
    assert digest(tflite(mode)) == cfg["sha256"]
    it, x, y = setup(mode)
    assert (
        list(x["quantization"]) == cfg["input"]
        and list(y["quantization"]) == cfg["output"]
    )
    assert rows.dtype == np.int8 and rows.shape[1] == 49 * 64
    chosen = np.arange(len(rows)) if keep is None else np.flatnonzero(keep)
    raw = np.full((len(rows), 5), -128, "i1")
    feed = rows.reshape(len(rows), 1, 49, 64, 1)
    sent = 0
    start = process_time_ns()
    for i in chosen:
        it.set_tensor(x["index"], feed[i])
        it.invoke()
        sent += 1
        raw[i] = it.get_tensor(y["index"]).reshape(5)
    dt = process_time_ns() - start
    assert sent == len(chosen)
    # Exactly 20 times the original weighted raw score: .75 max + .25 mean of five outputs.
    z = raw.max(1).astype("i") * 15 + raw.sum(1, dtype="i")
    return z, raw, sent, dt


def original(raw, cfg):
    # Reproduce the ESP32 code including its sequential float32 sum at exact ties.
    v = (raw.astype("f") - cfg["output"][1]) * np.float32(cfg["output"][0])
    total = np.zeros(len(v), dtype="f")
    for col in v.T:
        total += col
    fp = v.max(1) * np.float32(0.75) + (total * np.float32(0.25)) / np.float32(5)
    return fp >= np.float32(cfg["cut"])


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:] or ["valid", "cal"]:
        for mode in MODES:
            z, q, n, ns = infer(mode, features(k, "int8"))
            np.savez(
                f"{k}.{mode}.npz",
                z=z,
                raw=q,
                base=original(q, loadjson(ROOT / "models/networks.json")[mode]),
            )
            print(k, mode, n, "invocations", round(ns / 1e9, 3), "CPU sec", flush=True)
