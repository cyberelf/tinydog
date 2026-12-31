"""Extra one-second embeddings on the 250 ms grid. Out-of-record requests map to zero features."""

import sys
import time

import mlx.core as mx
import numpy as np

from beats import Encoder
from data import load
from fbank import batch
from longview import paths
from prior import index_neighbours


def compute(m, x, idx, save=None):
    shape = (len(x), 6, 4, 768)
    out = (
        np.empty(shape, "float16")
        if save is None
        else np.lib.format.open_memmap(save, "w+", "float16", shape=shape)
    )
    tic = time.time()
    for i in range(0, len(x), 64):
        ix = idx[i : i + 64]
        r = ix[:, 2]
        z = np.concatenate(
            [x[ix[:, 1], 4000:], x[r, 8000:12000] * (r >= 0)[:, None]], axis=1
        )
        a = np.asarray(m(mx.array(batch(z)[:, :96].numpy()))).astype("float16")
        if not np.isfinite(a).all():
            raise ValueError("quarter")
        out[i : i + 64] = a
        if save and i % 2048 == 0:
            print(save, i, len(x), round(time.time() - tic, 1), flush=True)
    if save:
        out.flush()
        print("done", save, flush=True)
    return out


if __name__ == "__main__":
    model = Encoder()
    for split in sys.argv[1:]:
        compute(
            model,
            load(split, "pcm"),
            index_neighbours(paths(split)),
            split + "_quarter.npy",
        )
