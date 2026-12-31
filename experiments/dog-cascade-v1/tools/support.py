import ctypes as c
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np
from audio4 import ROOT, digest, loadjson
from groups import TRAIN, part
from prep import SR, anno, coverage
from prepare6 import index
from targets import refs

MODES = ("accuracy", "compact", "adapted")
PARTS = ("valid", "cal", "test", "fresh")
FRONT = ("raw", "mel")
LEVELS = (1000, 995, 990, 980, 950)


def utc():
    return datetime.now(UTC).isoformat()


def ptr(a):
    assert a.flags.c_contiguous
    return c.c_void_p(a.ctypes.data)


@lru_cache
def labels(k):
    if k in TRAIN:
        return part(k)["y"]
    if k == "valid":
        return refs("valid")[0]
    assert k == "cal"
    m = index("cal")
    events = anno("cal")
    return np.array(
        [
            coverage(events[path], t / SR)[0] > 0
            for path, t in zip(m["paths"], m["offsets"])
        ]
    )


def tflite(mode):
    return ROOT / "esp32/profiles" / mode / "slot0.tflite"


def rules_dir():
    return ROOT / "esp32/main"


def threshold(a, y, r):
    x = np.sort(a[y])
    return int(x[len(x) * (1000 - r) // 1000])


def cutoff(z, r):
    return min(threshold(z[k], labels(k), r) for k in ("valid", "cal"))


def check_frozen():
    d = loadjson(ROOT / "selection.json")
    for name, h in d["hashes"].items():
        assert digest(ROOT / name) == h, name
    return d
