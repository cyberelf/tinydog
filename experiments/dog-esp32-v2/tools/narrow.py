"""Drop the last 256x512 matrix and learn the 64-channel projection directly."""

import sys

import mlx.core as mx
import numpy as np
from backbone import T, layers


def narrow(p):
    x = np.load(T / f"{p}.npy", mmap_mode="r")
    blocks = []
    for i, s, d, w, b in layers(7):
        if i == 7 and not d:
            break
        blocks.append(
            (
                s,
                d,
                mx.array(w.transpose((2, 0, 1, 3) if d else (3, 0, 1, 2)).copy()),
                mx.array(b),
            )
        )

    @mx.compile
    def fn(a):
        for s, d, w, b in blocks:
            if s == 2:
                a = mx.pad(a, [(0, 0), (0, 1), (0, 1), (0, 0)])
            a = mx.conv2d(
                a,
                w,
                stride=s,
                padding=int(s == 1 and w.shape[1] > 1),
                groups=b.shape[0] if d else 1,
            )
            a = mx.maximum(a + b, 0)
        return a

    ids = np.load(T / f"{p}_labels.npz")["ids"]
    first = np.r_[True, np.diff(ids) != 0]
    indices = np.arange(len(x)) + np.cumsum(first)
    inputs = np.empty((len(ids) + first.sum(), 48, 64, 1), dtype="i1")
    inputs[indices, :, :, 0] = x[:, 48:]
    inputs[indices[first] - 1, :, :, 0] = x[first, :48]
    a = np.concatenate(
        [
            np.asarray(fn(mx.array(inputs[j : j + 256].astype("f") / 16)))
            for j in range(0, len(inputs), 256)
        ]
    )
    pair = np.concatenate([a[indices - 1], a[indices]], axis=1)
    np.save(T / f"{p}_mean70.npy", pair.mean(2).astype("f2"))
    np.save(T / f"{p}_map70.npy", pair.astype("f2"))
    print(p, pair.shape, flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:] or [
        "valid",
        "cal",
        "strong",
        "room",
        "weak",
        "strong4000",
        "room4000",
    ]:
        narrow(p)
