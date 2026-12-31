"""Fixed offline, per-recording transforms. They never read labels or other recordings."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, uniform_filter1d

FS = 16000
PEAK = 10 ** (-1 / 20)
RMS = 10 ** (-23 / 20)
BOOST = 10 ** (18 / 20)
HIGH = signal.butter(2, 80, btype="highpass", fs=FS, output="sos")
VARIANTS = ("raw", "rms", "peak", "highpass", "denoise", "chain", "agc")
MIXES = {
    "raw_rms": ("raw", "rms"),
    "raw_chain": ("raw", "chain"),
    "ensemble": ("raw", "rms", "peak", "highpass", "denoise", "chain", "agc"),
}


def safe_gain(w, g):
    return w * min(BOOST, PEAK / max(1e-9, float(np.max(np.abs(w)))), g)


def level(w):
    return safe_gain(
        w, RMS / max(1e-9, float(np.sqrt(np.mean(w * w, dtype="float64"))))
    )


def filter80(w):
    return signal.sosfiltfilt(HIGH, w, padlen=min(12, len(w) - 1))


def attenuate(w):
    # Noise floor per bin from the quietest fifth. Never attenuate by more than 12 dB.
    n = len(w)
    padded = np.pad(w, (0, max(0, 512 - n)))
    _, _, z = signal.stft(padded, fs=FS, nperseg=512, noverlap=384)
    power = np.abs(z) ** 2
    floor = np.quantile(power, 0.2, axis=1, keepdims=True)
    gain = np.sqrt(np.clip(1 - 2.5 * floor / (power + 1e-14), 10 ** (-12 / 10), 1))
    _, out = signal.istft(
        z * gaussian_filter(gain, (1.0, 1.5)), fs=FS, nperseg=512, noverlap=384
    )
    return out[:n]


def process(v, name):
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected a nonempty, finite mono signal")
    if name == "raw":
        x = a
    elif name == "peak":
        x = safe_gain(a, BOOST)
    elif name == "rms":
        x = level(a)
    elif name == "highpass":
        x = filter80(a)
    elif name == "denoise":
        x = attenuate(a)
    elif name == "chain":
        x = level(attenuate(filter80(a)))
    elif name == "agc":
        rms = np.sqrt(np.maximum(1e-14, uniform_filter1d(a * a, 6400, mode="nearest")))
        gains = uniform_filter1d(np.minimum(RMS / rms, BOOST), 1600, mode="nearest")
        x = a * gains
        x = x / max(1.0, np.max(np.abs(x)) / PEAK)
    else:
        raise ValueError(name)
    assert x.shape == a.shape and np.isfinite(x).all()
    return x.astype("f")
