"""Common signal path and chunk assignment. Each 1 s decision appears exactly once."""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
M = ROOT / "models"
E = ROOT / "encoder"
SR = 16000
CHUNK = 160000
HOP = 8000


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sig(w):
    return hashlib.sha256(w.astype("<f4", copy=False).tobytes()).hexdigest()


def dump(path, obj, exclusive=False):
    with Path(path).open("x" if exclusive else "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def loadjson(path):
    return json.loads(Path(path).read_text())


def signal(path):
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("expected finite, nonempty audio")
    w = a.mean(1)
    return w if sr == SR else resample_poly(w, SR, sr)


def chunks(w):
    n = max(1, 1 + (len(w) - SR) // HOP)
    # Nineteen half-second starts per ten-second clip. Adjacent chunks share context.
    origins = list(range(0, max(1, n - 19), 16))
    if n > 19:
        origins.append(n - 19)
    centers = np.array(origins) + 9
    grid = np.arange(n)
    owners = np.searchsorted(centers[1:] + centers[:-1], 2 * grid, side="left")
    for i, o in enumerate(origins):
        v = w[o * HOP : o * HOP + CHUNK]
        slots = grid[owners == i] - o
        assert len(slots) and slots.min() >= 0 and slots.max() <= 18
        yield np.pad(v, (0, CHUNK - len(v))), o, slots, len(v)


def rms(w):
    return float(np.sqrt(np.mean(w * w, dtype=np.float64)))


def norm(w):
    return w * min(
        10 ** (18 / 20),
        10 ** (-23 / 20) / max(rms(w), 1e-8),
        0.89125094 / max(float(abs(w).max()), 1e-8),
    )
