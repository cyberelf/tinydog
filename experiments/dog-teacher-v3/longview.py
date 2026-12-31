"""Encode one continuous context region. The middle second starts 0.48 s after the left edge."""

import sys
import time

import mlx.core as mx
import numpy as np

from beats import Encoder
from data import load
from fbank import batch
from prior import index_neighbours, names


def paths(split):
    if split == "bg":
        return np.repeat(np.arange(len(load(split, "pcm")) // 9), 9)
    if split == "desed":
        return load(split, "paths")
    return names(split)


def expand(x, ix):
    a, b, c = ix.T
    # Zero extension only for missing windows at real file boundaries.
    return np.concatenate(
        [
            x[a, 320:8000] * (a[:, None] >= 0),
            x[b],
            x[c, 8000:15680] * (c[:, None] >= 0),
        ],
        1,
    )


def encode(model, x, ix):
    return np.asarray(model(mx.array(batch(expand(x, ix))[:, :192].numpy()))).astype(
        "float16"
    )


def make(model, split):
    x = load(split, "pcm")
    index = index_neighbours(paths(split))
    assert len(index) == len(x)
    out = np.lib.format.open_memmap(
        split + "_long.npy", mode="w+", shape=(len(x), 12, 4, 768), dtype="float16"
    )
    tic = time.time()
    for j in range(0, len(x), 48):
        v = encode(model, x, index[j : j + 48])
        assert np.isfinite(v).all()
        out[j : j + 48] = v
        if j % 1536 == 0:
            print(split, j, len(x), round(time.time() - tic, 1), flush=True)
    out.flush()
    print("done", split, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    m = Encoder(long=True)
    for split in sys.argv[1:]:
        make(m, split)
