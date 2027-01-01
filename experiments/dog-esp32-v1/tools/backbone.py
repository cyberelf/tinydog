"""Frozen acoustic transfer from the same YAMNet as V8. Extract, never train on development."""

import hashlib
import os
from pathlib import Path

import h5py
import numpy as np

T = Path(os.environ["T"])
WEIGHTS = Path(os.environ["P"]).parent / "dog-teacher-v8" / "yamnet.h5"


def layers(max_i=14):
    if (
        hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        != "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"
    ):
        raise ValueError("unexpected weights")
    with h5py.File(WEIGHTS, "r") as f:
        for i in range(1, max_i + 1):
            for kind in ("conv",) if i == 1 else ("depthwise_conv", "pointwise_conv"):
                key = f"layer{i}/{kind}"
                stride = 2 if i in (1, 3, 5, 7, 13) and kind != "pointwise_conv" else 1
                dw = kind == "depthwise_conv"

                def read(k, x):
                    return f[k + "/" + k + "/" + x + ":0"][:]

                w = read(key, "depthwise_kernel" if dw else "kernel")
                beta, mean, v = [
                    read(key + "/bn", k)
                    for k in ("beta", "moving_mean", "moving_variance")
                ]
                a = 1.0 / np.sqrt(v + 1.0e-4)
                w = w * (a[None, None, :, None] if dw else a[None, None, None, :])
                yield i, stride, dw, w, beta - mean * a
