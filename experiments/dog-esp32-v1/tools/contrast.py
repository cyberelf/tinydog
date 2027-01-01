"""Bit-exact integer input transforms shared by desktop and firmware exports."""

import numpy as np


def normalize(x):
    """Two integer contrast channels per half. Never use future samples."""
    assert x.shape[-2:] == (48, 64) and x.dtype == np.int8
    x = x.astype(np.int16)
    full = (x.sum((-1, -2), dtype=np.int32, keepdims=True) + 1536) // 3072
    band = (x.sum(-2, dtype=np.int32, keepdims=True) + 24) // 48
    return np.stack([x - full, x - band], axis=-1).clip(-128, 127).astype("i1")
