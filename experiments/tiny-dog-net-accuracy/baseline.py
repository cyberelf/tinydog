"""Original Nano front end for the paired evaluation."""

import numpy as np

N = 16000


def filters():
    hz = 700 * (np.exp(np.linspace(np.log1p(80 / 700), np.log1p(7600 / 700), 34)) - 1)
    f = np.arange(257)[:, None] * N / 512
    return np.maximum(
        0, np.minimum((f - hz[:-2]) / np.diff(hz)[:-1], (hz[2:] - f) / np.diff(hz)[1:])
    ).astype("f")


MEL = filters()
WIN = np.hanning(400).astype("f")


def features(w):
    f = np.lib.stride_tricks.sliding_window_view(w, 400, axis=-1)[:, ::320, :] * WIN
    a = np.abs(np.fft.rfft(f, n=512, axis=-1)).astype("f") ** 2
    mel = a @ MEL
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    return np.maximum(-1.0, 1.0 + (db - db.max((1, 2), keepdims=True)) / 35.0).astype(
        "f"
    )
