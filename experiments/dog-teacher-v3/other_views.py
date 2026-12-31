"""Extra time views for the frozen V2 comparison and the new 1.96 s detector."""

import gc
import sys
import time

import mlx.core as mx
import numpy as np

import quarter
from beats import Encoder
from data import load
from longview import encode
from prior import index_neighbours, names


def paths(k):
    if k in ("train", "valid", "test"):
        return names(k)
    if k == "bg":
        return np.repeat(np.arange(len(load(k, "pcm")) // 9), 9)
    return load(k, "paths")


def make(k, both):
    t = time.time()
    p = paths(k)
    index = index_neighbours(p)
    x = np.array(load(k, "pcm"))
    if both:
        q = quarter.compute(Encoder(), x, index)
        np.save(k + "_quarter.npy", q)
        print("quarter", k, len(x), round(time.time() - t, 2), flush=True)
        del q
    model = Encoder(long=True)
    out = np.empty((len(x), 12, 4, 768), "float16")
    for j in range(0, len(x), 48):
        v = encode(model, x, index[j : j + 48])
        assert np.isfinite(v).all()
        out[j : j + 48] = v
        if j % 3072 == 0:
            print("long", k, j, len(x), round(time.time() - t, 2), flush=True)
    del x
    np.save(k + "_long.npy", out)
    print("done", k, round(time.time() - t, 2), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        make(k, k in ("cal", "fresh"))
        gc.collect()
        mx.clear_cache()
