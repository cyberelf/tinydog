"""Check numeric behavior and yes/no readout on supplemental training sounds only."""

import time
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from input16 import Recordings
from mel16 import mel
from omni16 import Thinker


def validate(model, x):
    h = mel(x)
    n = len(h)
    outputs = []
    a = model.sound(h, outputs)
    mx.eval(a)
    assert a.shape == (((n + 1) // 2) // 2, 3584)
    # Two-second blocks have no cross-block attention inside the audio encoder.
    if n > 200:
        short = model.sound(h[:200])
        b = np.asarray(a[:50].astype(mx.float32))
        c = np.asarray(short.astype(mx.float32))
        rel = np.linalg.norm(b - c) / np.linalg.norm(c)
        print("2 s relative difference", float(rel), flush=True)
        if rel > 0.02:
            raise ValueError("unexpected cross-block influence")
    ref, best = model.score(x, ("voice", "broad"), True)
    test, _ = model.score(x, ("voice", "broad"))
    print("subset vs all", ref, best, test, flush=True)
    if np.max(abs(ref - test)) > 0.35 or not np.isfinite(test).all():
        raise ValueError("readout inconsistency")
    return ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models/omni16"))
    a = ap.parse_args()
    data = Recordings("supplement")
    start = time.time()
    model = Thinker(a.assets)
    print("loaded", round(time.time() - start, 1), flush=True)
    validate(model, data[177])
    print("prepared", round(time.time() - start, 1), flush=True)
    for kind, index in [
        ("bark", 177),
        ("voice", 99),
        ("water", 230),
        ("growl", 390),
        ("bark", 667),
        ("laugh", 962),
        ("breath", 407),
        ("yip", 221),
        ("silent", None),
    ]:
        w = data[index] if index is not None else np.zeros(48000, "f")
        t = time.time()
        scores, words = model.score(w, ("voice", "broad"), True)
        print(
            kind,
            index,
            len(w),
            np.round(scores, 2),
            words,
            round(time.time() - t, 3),
            round(mx.get_peak_memory() / 1.0e9, 3),
            flush=True,
        )
