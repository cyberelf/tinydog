"""Frozen audio trunk. Save maps for training, processing each new half only once."""

import sys
import time

import mlx.core as mx
import numpy as np
from backbone import T, layers


def extract(part, split=7, taps=(7, 9, 10, 11, 12), maps=(7, 9)):
    start = time.perf_counter()
    x = np.load(T / (part + ".npy"), mmap_mode="r")
    ids = np.load(T / (part + "_labels.npz"))["ids"]
    first = np.r_[True, np.diff(ids) != 0]
    assert not np.any((x[1:, :48] != x[:-1, 48:]).any((1, 2)) & ~first[1:])
    insert = np.cumsum(first)
    end = np.arange(len(ids)) + insert
    halves = np.empty((len(x) + insert[-1], 48, 64, 1), "i1")
    halves[end, :, :, 0] = x[:, 48:]
    halves[end[first] - 1, :, :, 0] = x[first, :48]
    trunk = []
    for i, s, d, w, b in layers(max(taps)):
        weight = mx.array(w.transpose((2, 0, 1, 3) if d else (3, 0, 1, 2)).copy())
        trunk.append((i, s, d, weight, mx.array(b)))

    def run(a, lo, hi):
        outs = []
        for i, s, d, w, b in trunk:
            if not lo <= i <= hi:
                continue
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
            if i in taps and not d:
                outs.append(a)
        return outs or [a]

    half = mx.compile(lambda a: run(a, 1, split)[-1])
    rest = mx.compile(lambda a: run(a, split + 1, max(taps)))
    saved = None
    for j in range(0, len(halves), 256):
        f = half(mx.array(halves[j : j + 256].astype("f") / 16))
        if saved is None:
            saved = np.empty((len(halves), *f.shape[1:]), "f")
        saved[j : j + 256] = np.asarray(f)
    del halves
    arrays = {}
    for j in range(0, len(x), 128):
        sub = end[j : j + 128]
        inputs = mx.array(np.concatenate([saved[sub - 1], saved[sub]], axis=1))
        results = ([inputs] if split in taps else []) + rest(inputs)
        if split == max(taps):
            results = [inputs]
        fields = {}
        for k, v in zip(taps, results, strict=True):
            if k in maps:
                fields[f"map{k}"] = v
            fields[f"mean{k}"] = v.mean(2)
        mx.eval(list(fields.values()))
        for field, v in fields.items():
            if field not in arrays:
                arrays[field] = np.empty((len(ids), *v.shape[1:]), "f2")
            arrays[field][j : j + 128] = np.asarray(v)
    for k, x in arrays.items():
        np.save(T / f"{part}_{k}.npy", x)
    print(
        part,
        split,
        len(saved),
        len(x),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    for p in sys.argv[1:] or ["valid", "cal", "strong", "room", "weak"]:
        extract(p)
