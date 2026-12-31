"""Cache one-second BEATs features with a single sequential pass over PCM."""

import gc
import sys
import time

import mlx.core as mx
import numpy as np

from beats import Encoder
from data import load
from fbank import batch


def short(encoder, w):
    return np.asarray(encoder(mx.array(batch(w)[:, :96].numpy()))).astype("float16")


def make(encoder, k):
    # Keep the external volume traffic sequential.
    w = np.array(load(k, "pcm"))
    tic = time.time()
    features = np.empty((len(w), 6, 4, 768), "float16")
    for j in range(0, len(w), 64):
        f = short(encoder, w[j : j + 64])
        assert np.isfinite(f).all()
        features[j : j + 64] = f
        if j % 2048 == 0:
            print(k, j, len(w), round(time.time() - tic, 1), flush=True)
    del w
    np.save(k + "_beats.npy", features)
    print("done", k, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    model = Encoder()
    for k in sys.argv[1:]:
        make(model, k)
        gc.collect()
