from datetime import UTC, datetime

import numpy as np


def utc():
    return datetime.now(UTC).isoformat()


def probes():
    x = np.zeros((8, 16000), dtype="i2")
    for i, v in enumerate([0, 512, -32768, 32767]):
        x[i] = v
    x[4, 6700] = 32767
    x[5] = np.rint(10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
    x[6] = np.random.default_rng(612).integers(-5000, 5001, size=16000)
    x[7, ::2] = -32768
    x[7, 1::2] = 32767
    return x
