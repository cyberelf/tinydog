"""Log-mel frontend shared with the streaming detector."""

import numpy as np
from scipy.fft import rfft


def filters(bands):
    edges = 700 * np.expm1(
        np.linspace(np.log1p(60 / 700), np.log1p(7800 / 700), bands + 2)
    )
    bins = np.arange(257)[:, None] * 16000 / 512
    return np.maximum(
        0,
        np.minimum(
            (bins - edges[:-2]) / np.diff(edges)[:-1],
            (edges[2:] - bins) / np.diff(edges)[1:],
        ),
    ).astype("f")


MEL = filters(64)
HANN = np.hanning(512).astype("f")


def powers(w):
    frames = (
        np.lib.stride_tricks.sliding_window_view(w, 512, axis=-1)[:, ::320, :] * HANN
    )
    return abs(rfft(frames, axis=-1)) ** 2


def feat(w):
    mel = powers(w) @ MEL
    return 10 * np.log10(np.maximum(mel, 1.0e-10))


def transform(x, mode):
    peak = x.max((1, 2), keepdims=True)
    if mode == "mel":
        return np.clip((x - peak) / 35 + 1.0, -1.0, 1.0)
    if mode == "level":
        return np.clip((x - (0.55 * peak + 9.0)) / 38.0 + 1.0, -1.0, 1.0)
    if mode == "volume":
        return np.clip((x - 22.0) / 42.0 + 1.0, -1.0, 1.0)
    if mode == "local":
        per = x.max(2, keepdims=True)
        return np.clip(1.0 + (x - np.maximum(peak - 22.0, per)) / 28.0, -1.0, 1.0)
    if mode == "clean":
        noise = x.mean(axis=1, keepdims=True)
        return np.clip((x - peak + 35.0) / 52.0 + (x - noise) / 47.0, -1.0, 1.0)
    if mode == "edge":
        return np.clip(
            (x - peak + 35.0) / 66.0 + (x - x.mean(axis=2, keepdims=True)) / 30.0,
            -1.0,
            1.0,
        )
    if mode == "focus":
        # Compress low-energy gaps. Use the same observed window at inference.
        high = (x.max(2, keepdims=True) > peak - 26.0).astype("f")
        return np.clip((x - peak) / 29.0 + 1.0, -1.0, 1.0) * high
    if mode == "norm":
        return np.clip(
            (x - x.mean((1, 2), keepdims=True))
            / (2.5 + 2.0 * x.std((1, 2), keepdims=True)),
            -1.0,
            1.0,
        )
    if mode == "flank":
        high = x.max(2, keepdims=True) > peak - 32
        return (
            np.clip(
                0.2
                + (x - np.maximum(peak - 23.0, x.max(2, keepdims=True))) / 35.0
                + (x - x.mean(axis=2, keepdims=True)) / 44.0,
                -1.0,
                1.0,
            )
            * high
        )
    raise ValueError(mode)
