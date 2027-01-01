"""Create aligned noisy versions of retained training clips using household training PCM."""

import ctypes
import json

import numpy as np
from contrast import normalize
from design4 import SEED
from prepare import WORK as T
from prepare import clips
from targets4 import background_ok


def level(signal):
    """Use the 90th percentile of quarter-second RMS levels for each track."""
    y = signal[: len(signal) // 4000 * 4000].reshape(-1, 4000)
    return max(1.0, float(np.percentile(np.sqrt((y * y).mean(1)), 90)))


def render():
    lib = ctypes.CDLL(str(T / "mel.so"))
    lib.extract.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    allowed = background_ok("room")
    retained = set(np.load(T / "room_labels.npz")["ids"])
    backgrounds = [
        v for i, v in enumerate(clips("room")) if i in retained and allowed[i]
    ]
    rng = np.random.default_rng(SEED + 1)
    stats = {}
    for p, offset in [("strong", 0), ("strong4000", 4000)]:
        ids = np.load(T / f"{p}_labels.npz")["ids"]
        assert (np.diff(ids) >= 0).all()
        unique, totals = np.unique(ids, return_counts=True)
        expected = dict(zip(unique, totals, strict=True))
        output = np.lib.format.open_memmap(
            T / f"{p}_overlay.npy",
            mode="w+",
            dtype="i1",
            shape=(len(ids) + len(unique), 48, 64, 2),
        )
        pos = 0
        for i, raw in enumerate(clips("strong")):
            if i not in expected:
                continue
            x = raw[offset:].astype("f")
            n = expected.pop(i)
            assert n == len(x) // 8000 - 1
            b = backgrounds[rng.integers(len(backgrounds))]
            start = rng.integers(max(1, len(b) - len(x) + 1))
            bg = np.resize(b[start:], len(x)).astype("f")
            delta = rng.uniform(-5, 12)
            wave = x + bg * (level(x) / level(bg) * 10 ** (-delta / 20))
            wave *= min(1.0, 31000 / max(1.0, float(abs(wave).max())))
            pcm = np.rint(wave).astype("i2")
            a = np.empty((n, 96, 64), "i1")
            assert lib.extract(pcm.ctypes.data, len(pcm), a.ctypes.data) == n
            parts = np.concatenate([a[:1, :48], a[:, 48:]])
            output[pos : pos + n + 1] = normalize(parts)
            pos += n + 1
        assert not expected and pos == len(output)
        output.flush()
        stats[p] = {
            "files": len(unique),
            "windows": len(ids),
            "background_files": len(backgrounds),
        }
        print(p, stats[p], flush=True)
    (T / "mixtures.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    render()
