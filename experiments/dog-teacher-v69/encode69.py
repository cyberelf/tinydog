"""Keep only anonymous scores and band statistics. No separated audio is written."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from cache11 import CACHE, index
from clock32 import mapping
from metal69 import Separator, parameters
from scipy.signal import resample_poly
from semantic import Semantic, windowed

TAGS = np.r_[0:100, 132, 494:503]
FREQ = np.array([0, 3, 6, 10, 16, 25, 38, 60, 91, 139, 217, 321])
WIDTH = len(TAGS) + 2 + 5 * (len(FREQ) - 1)
WAVE = 160000


def signs(tag, signals):
    a = np.stack([windowed(x) for x in signals])
    # Preserve energy ratios separately from the controlled gain of the tagger.
    rms = np.sqrt((a * a).mean(-1)).clip(1.0e-7)
    peak = abs(a).max(-1).clip(1.0e-7)
    norm = a * np.minimum(20.0, 0.08 / rms)[..., None]
    prob = tag.infer(norm.reshape(-1, 16000))[0][:, TAGS].reshape(3, 19, -1)
    frame = a.reshape(3, 19, 25, 640)
    ft = np.fft.rfft(frame * np.hanning(640))
    power = np.add.reduceat(abs(ft) ** 2, FREQ[:-1], axis=-1)
    total = power.mean(axis=2)
    log = np.log(power + 1.0e-8)
    bands = np.concatenate(
        [
            np.log(total + 1.0e-8),
            log.std(2),
            log.max(2),
            np.log(power[:, :, :12].mean(2) + 1.0e-8),
            np.log(power[:, :, 13:].mean(2) + 1.0e-8),
        ],
        -1,
    )
    data = np.concatenate(
        [prob, np.log(rms)[..., None], np.log(peak)[..., None], bands], axis=-1
    )
    if data.shape != (3, 19, WIDTH) or not np.isfinite(data).all():
        raise ValueError("tag summary")
    return data.transpose(1, 0, 2).astype("f")


def infer(sep, tag, wave, q):
    up = resample_poly(wave, 2, 1)
    out = sep.infer(up[None], q)[0]
    z = resample_poly(out, 1, 2)
    return signs(tag, (wave, z, wave - z))


def read(p, q=0):
    owner = mapping(p).owner[:, ::2]
    x = np.load(CACHE / p / f"sep69_{q}.npy", mmap_mode="r")
    if x.shape != (*owner.shape, 3, WIDTH):
        raise ValueError("shape")
    return x[owner]


def process(net, tag, p, q):
    folder = CACHE / p
    path = folder / f"sep69_{q}.npy"
    if path.exists():
        read(p, q)
        return
    n = len(index(p)["chunks"])
    pcm = np.memmap(folder / "pcm.bin", dtype="f", mode="r", shape=(n, WAVE))
    tmp = path.with_suffix(".partial")
    marker = path.with_suffix(".position")
    i = int(marker.read_text()) if marker.exists() else 0
    if not (0 <= i <= n):
        raise ValueError("position")
    z = np.lib.format.open_memmap(
        tmp, mode="r+" if i else "w+", dtype="f", shape=(n, 19, 3, WIDTH)
    )
    t = time.monotonic()
    for j in range(i, n):
        z[j] = infer(net, tag, pcm[j], q)
        if (j + 1) % 32 == 0 or j == i or j == n - 1:
            z.flush()
            marker.with_suffix(".temp").write_text(str(j + 1))
            marker.with_suffix(".temp").replace(marker)
            print(
                p,
                q,
                j + 1,
                n,
                round(time.monotonic() - t, 2),
                round(mx.get_peak_memory() / 2**30, 2),
                time.strftime("%T"),
                flush=True,
            )
    if not np.isfinite(z).all():
        raise ValueError("incomplete")
    del z
    tmp.replace(path)
    marker.unlink(missing_ok=True)
    read(p, q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--query", type=int, default=0)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--v8", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    mx.set_cache_limit(240 * 1024**2)
    model = Separator(*parameters(a.assets), True)
    tag = Semantic(a.v8 / "yamnet.h5", "cpu")
    for p in a.parts:
        process(model, tag, p, a.query)
