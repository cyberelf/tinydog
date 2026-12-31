"""128-channel log mel front end, matching the shipped Whisper preprocessor.
Audio is 16 kHz mono. A sample is never normalized with another file's peak.
"""

from functools import lru_cache
import numpy as np
from scipy.fft import rfft


@lru_cache(None)
def bank():
    # Linear below 1 kHz, logarithmic above. Integrate unit-area triangles.
    left = 15.0
    step = np.log(6.4) / 27.0
    mel = np.linspace(0.0, left + np.log(8.0) / step, 130)
    c = np.where(mel <= left, (200.0 / 3) * mel, 1000.0 * np.exp(step * (mel - left)))
    f = np.arange(201, dtype="d")[:, None] * 40
    m = np.maximum(
        0.0,
        np.minimum((f - c[:-2]) / (c[1:-1] - c[:-2]), (c[2:] - f) / (c[2:] - c[1:-1])),
    )
    return (m * (2.0 / (c[2:] - c[:-2]))).astype("f")


WINDOW = np.hanning(401)[:-1].astype("f")


def mel(w):
    n = len(w)
    if not 0 < n <= 480000:
        raise ValueError("one nonempty audio block of at most 30 s expected")
    # Standard 30-second right padding. Read only frames overlapping real samples.
    t = max(4, (n + 159) // 160)
    tail = max(0, min(480000 - n, (t + 3) * 160 - n))
    x = np.pad(w.astype("f", copy=False), (0, tail))
    x = np.pad(x, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160][: t + 1]
    energy = np.abs(rfft(frames * WINDOW, n=400, axis=1)) ** 2
    h = np.log10(np.maximum(energy @ bank(), 1.0e-10))
    return ((np.maximum(h[:t], h.max() - 8.0) + 4.0) / 4.0).astype("f")


def verify():
    from transformers import WhisperFeatureExtractor

    fn = WhisperFeatureExtractor(feature_size=128)
    rng = np.random.default_rng(1601)
    for n in (16000, 15439, 159989, 160000, 480000):
        x = (rng.standard_normal(n) * 0.13).astype("f")
        y = fn(x, sampling_rate=16000, return_tensors="np", return_attention_mask=True)
        ref = y["input_features"][0].T[: int(y["attention_mask"].sum())]
        a = mel(x)
        err = abs(a - ref)
        print(n, a.shape, float(err.max()), float(err.mean()), flush=True)
        assert err.mean() < 0.000004 and err.max() < 0.0005


if __name__ == "__main__":
    verify()
