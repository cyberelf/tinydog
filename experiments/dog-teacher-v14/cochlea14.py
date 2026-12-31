"""A 10 ms sound-onset view, retaining tonal structure and short transients.
No label, recording ID, or other utterance contributes to inference.
"""

import sys
import time
from functools import lru_cache

import numpy as np
from cache11 import CACHE, index, waves
from scipy.fft import irfft, rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

SR = 16000
HOP = 160
BANDS = 32
N = 512


@lru_cache(maxsize=1)
def filters():
    f = np.linspace(0, SR / 2, N // 2 + 1)
    erb = 21.4 * np.log10(1 + 0.00437 * f)
    knots = np.linspace(erb[1], erb[-1], BANDS + 2)
    tri = np.maximum(
        0, 1 - np.abs((erb[None, :] - knots[1:-1, None]) / (knots[1] - knots[0]))
    )
    return (tri / np.maximum(tri.sum(1, keepdims=True), 1e-8)).T.astype("f")


def power(q):
    x = np.abs(rfft(q, n=N, axis=-1, workers=1))
    return x * x


def transform(w):
    n = (len(w) + 639) // 640
    y = np.pad(w.astype("f"), (120, n * 640 - len(w) + 120))
    q = np.lib.stride_tricks.sliding_window_view(y, 400)[::160]
    if q.shape != (4 * n, 400):
        raise ValueError("onset alignment")
    q = q - q.mean(1, keepdims=True)
    spectra = power(q * np.hanning(400).astype("f"))
    bands = spectra @ filters()
    db = 10 * np.log10(1e-9 + bands)
    a = 10 * np.log10(1e-9 + bands.mean(1))
    lim = np.max(a)
    floor = max(lim - 64.0, -85.0)
    b0 = np.maximum(db, floor)
    diff = np.diff(b0, axis=0, prepend=b0[:1])
    flux = np.maximum(0, diff)
    rise = np.maximum(0, b0 - maximum_filter1d(np.vstack([b0[:1], b0[:-1]]), 3, axis=1))
    # Short-term periodicity, explicitly separating weak local pitch from broadband bursts.
    ac = irfft(spectra, n=N, axis=1, workers=1)[:, :200]
    ac = ac / np.maximum(ac[:, :1], 1e-7)
    periodic = []
    for i, j in [(9, 24), (24, 47), (47, 88), (88, 170)]:
        s = ac[:, i:j]
        periodic.extend([s.max(1), s.argmin(1) / (j - i), s.argmax(1) / (j - i)])
    energy = a - lim
    p = np.maximum(bands, 1e-9)
    p = p / p.sum(1, keepdims=True)
    freq = np.arange(BANDS)
    contour = [
        energy,
        a - uniform_filter1d(a, 31),
        np.diff(a, prepend=a[0]),
        p @ freq,
        np.sqrt((p * freq**2).sum(1) - (p @ freq) ** 2 + 1e-5),
        np.abs(q).max(1) / np.sqrt(np.mean(q**2, axis=1) + 1e-10),
        (np.sign(q[:, 1:]) != np.sign(q[:, :-1])).mean(1),
        (p * np.log(p)).sum(1),
        flux.mean(1),
        flux.max(1),
        rise.mean(1),
        rise.max(1),
    ]
    for part in np.split(flux, 4, axis=1):
        contour.append(part.mean(1))
    acoustic = np.column_stack(contour + periodic).reshape(n, -1)
    centered = b0 - b0.mean(1, keepdims=True)
    fine = [
        x.reshape(n, 2, -1, BANDS).mean(2).reshape(n, -1)
        for x in [centered, flux, np.minimum(0, diff)]
    ]
    out = np.column_stack([acoustic, *fine]).astype("f2")
    if not np.isfinite(out).all():
        raise ValueError("invalid time-frequency cue")
    return out


def make(p):
    file = CACHE / p / "cochlea14.npy"
    if not file.is_file():
        x = np.concatenate([transform(w) for _, w in waves(p)])
        np.save(file, x)
    a = np.load(file, mmap_mode="r")
    assert len(a) == index(p)["files"][-1][3]
    return a


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, make(p).shape, time.strftime("%T"), flush=True)
