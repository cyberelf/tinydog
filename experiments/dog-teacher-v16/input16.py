"""Waveform-only input reader. Only array sizes and chunk offsets are consumed."""

import json
from pathlib import Path
import numpy as np

CACHE = Path("cache10")


class Recordings:
    def __init__(self, part):
        directory = CACHE / part
        d = json.loads((directory / "manifest.json").read_text())
        self.files = d["files"]
        self.chunks = np.asarray(d["chunks"])
        self.pos = np.searchsorted(
            self.chunks[:, 0],
            np.array([f[2] for f in self.files] + [self.files[-1][3]]),
        )
        self.data = np.memmap(directory / "pcm.bin", dtype="f", mode="r").reshape(
            -1, 160000
        )
        if len(self.chunks) != len(self.data):
            raise ValueError("manifest mismatch")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        _, n, a, b = self.files[i]
        out = []
        for j in range(*self.pos[i : i + 2]):
            m, o, l, r = self.chunks[j]
            if not a <= m < o <= b:
                raise ValueError("invalid file boundary")
            out.append(self.data[j, l * 640 : r * 640])
        x = np.concatenate(out)[:n]
        if len(x) != n or not np.isfinite(x).all():
            raise ValueError("invalid signal")
        return x


def segments(w):
    n = len(w)
    if n <= 160000:
        yield 0, w
    else:
        hop = 128000
        for i in range(0, n - 32000, hop):
            a = min(n - 160000, i)
            yield a, w[a : a + 160000]
            if a + 160000 == n:
                break
