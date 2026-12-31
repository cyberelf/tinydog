"""Prepare non-overlapping half-second PCM buffers. Each window uses two consecutive buffers."""

import sys

import numpy as np
import prep
from audio4 import HOP
from targets import audit


def pack(key):
    a = prep.metadata(key)
    block, slot, offset = a["ix"].T
    names = a["paths"][block]
    heads = offset == 0
    assert np.array_equal(np.r_[True, names[1:] != names[:-1]], heads)
    assert (np.diff(offset)[~heads[1:]] == HOP).all()
    right = np.arange(len(block), dtype="i") + heads.cumsum(dtype="i")
    assert right[-1] + 1 == len(block) + len(set(names))
    x = prep.pcm(key)
    raw = np.empty((int(right[-1]) + 1, HOP), dtype="<i2")

    def put(i, which):
        waves = x[block[i], (slot[i] + which) * HOP : (slot[i] + which + 1) * HOP]
        raw[right[i] + which - 1] = np.clip(
            np.rint(waves * 32768), -32768, 32767
        ).astype("<i2")

    for i, first in enumerate(heads):
        if first:
            put(i, 0)
        put(i, 1)
    tags = np.empty((0, 25), dtype="u1")
    if len(a["frames"]):
        frames = a["frames"].reshape(-1, 2, 25, 2).max(-1)
        tags = np.zeros((len(raw), 25), dtype="u1")
        for j in (0, 1):
            tags[right + j - 1] = frames[:, j, :]
        assert np.array_equal(tags[right - 1], frames[:, 0])
        assert np.array_equal(tags[right], frames[:, 1])
    np.savez(
        key + "_index.npz",
        right=right,
        paths=names,
        offsets=offset,
        groups=a["group"][block],
        tags=tags,
    )
    raw.tofile(key + ".pcm")
    print("pcm", key, len(raw), len(right), flush=True)


def index(name):
    with np.load(name + "_index.npz") as a:
        return dict(a)


def pcm(name):
    return np.memmap(name + ".pcm", mode="r", dtype="<i2").reshape(-1, HOP)


def main():
    for name in sys.argv[1:]:
        if name in prep.BARK:
            prep.MEMORY[name] = None
            prep.bark(name)
            pack(name)
        elif name == "real":
            for k in ("room", "cal", "extra", "gain", "mix", "cats"):
                prep.MEMORY[k] = None
            prep.domestic("real")
            del prep.MEMORY["cal"]
            prep.augment()
            del prep.MEMORY["gain"]
            for k in ("room", "extra", "mix", "cats"):
                pack(k)
                del prep.MEMORY[k]
        elif name == "fresh":
            prep.MEMORY[name] = None
            prep.domestic(name)
            pack(name)
        elif name == "audit":
            audit()
        else:
            raise ValueError(name)
        if name != "train":
            prep.MEMORY.pop(name, None)


if __name__ == "__main__":
    main()
