"""ATST/PaSST on speech and stationary-noise attenuated views of the input."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from backbone import Encoder
from cache11 import CACHE, index
from residual13 import create
from scene11 import summarize
from tables11 import clip_features, context_features, dense_features, layout


def encode(p, key, net, bs):
    base = CACHE / p
    out = base / ("res13_" + key + ".bin")
    m = index(p)
    if out.exists():
        assert out.stat().st_size == m["files"][-1][3] * 40 * 2
        return
    x = np.memmap(base / "filtered13.bin", dtype="f2", mode="r").reshape(-1, 2, 160000)
    assert len(x) == len(m["chunks"])
    tmp = out.with_suffix(".partial")
    t = time.time()
    with tmp.open("wb") as f:
        for i in range(0, len(x), bs):
            a = x[i : i + bs].astype("f")
            z = net(a.reshape(-1, 160000))[:, :, -20:].reshape(len(a), 2, 250, 20)
            z = z.transpose(0, 2, 1, 3).reshape(len(a), 250, 40)
            for j, (left, right, l, r) in enumerate(m["chunks"][i : i + bs]):
                assert right - left == r - l
                z[j, l:r].astype("f2").tofile(f)
    tmp.replace(out)
    print("res13", key, p, round(time.time() - t, 1), time.strftime("%T"), flush=True)


def tracks(p, key):
    base = CACHE / p
    f = np.memmap(base / ("res13_" + key + ".bin"), mode="r", dtype="f2").reshape(
        -1, 40
    )
    orig = np.memmap(base / (key + ".bin"), mode="r", dtype="f2").reshape(-1, 788)[
        :, 768:
    ]
    return orig.astype("f"), f[:, :20].astype("f"), f[:, 20:].astype("f")


def table(p, keys):
    base = CACHE / p
    files = index(p)["files"]
    g = layout(files)[0]
    data = [tracks(p, k) for k in keys]
    x, y, z = [np.mean(q, axis=0) for q in zip(*data, strict=True)]
    # Raw, speech attenuated and stationary-noise attenuated evidence.
    for name, v in [("res", y), ("station", z), ("paired", np.column_stack([y, z]))]:
        grid = dense_features(v, files)
        top = grid[:, : v.shape[1]]
        d = dense_features(v - (x if name != "paired" else np.tile(x, (1, 2))), files)
        local = top[:, [0, 1, 4, 6, 7, 10, 12]]
        table = np.column_stack(
            [
                grid,
                d[:, : 2 * v.shape[1]],
                context_features(local, g),
                clip_features(local, g),
            ]
        ).astype("f")
        scene = np.column_stack(
            [summarize(grid[:, : 2 * v.shape[1]], g), summarize(d[:, : v.shape[1]], g)]
        )
        for suffix, m in [("local", table), ("scene", scene)]:
            if not np.isfinite(m).all():
                raise ValueError(p)
            np.save(
                base / ("f13_" + name + "_" + "_".join(keys) + "_" + suffix + ".npy"), m
            )


def extract(p, keys, device, assets, bs=6, workers=1):
    if any(not (CACHE / p / ("res13_" + key + ".bin")).exists() for key in keys):
        create(p, assets, workers)
    for key in keys:
        if not (CACHE / p / ("res13_" + key + ".bin")).exists():
            net = Encoder(key, device)
            encode(p, key, net, bs)
            del net
            if device == "mps":
                torch.mps.empty_cache()
    table(p, keys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--keys", nargs="+", default=["atst"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(2)
    for p in a.parts:
        extract(p, a.keys, a.device, a.assets, a.batch, a.workers)
