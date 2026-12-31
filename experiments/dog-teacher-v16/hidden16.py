"""Pool the 12th, 23rd and 32nd audio blocks; no text is given to the network."""

import argparse
from pathlib import Path
import time
import numpy as np
import mlx.core as mx
from input16 import CACHE, Recordings
from mel16 import mel
from omni16 import A, Thinker

TAPS = ("a12", "a23", "a32")


def embeddings(net, w):
    # One statistic per 0.5 s. No inference batch can cross a recording boundary.
    h = max(2, len(w) // 8000)
    out = []
    for i in range(0, len(w), 480000):
        taps = []
        net.sound(mel(w[i : i + 480000]), taps)
        if len(taps) != 3:
            raise ValueError("unexpected network depth")
        z = mx.stack(taps, axis=1)
        z = mx.fast.layer_norm(z, None, None, 1e-5)
        out.append(z)
    x = mx.concatenate(out)
    extra = h * 25 - len(x)
    if extra > 0:
        x = mx.concatenate([x, mx.broadcast_to(x[-1:], (extra, 3, 1280))])
    z = x[: h * 25].reshape(h, 25, 3, 1280).mean(1)
    u = np.asarray(z.astype(mx.float16))
    if u.shape != (h, 3, 1280) or not np.isfinite(u).all():
        raise ValueError("invalid output")
    return u


def make(p, net, limit=None):
    root = CACHE / p
    wave = Recordings(p)
    n = np.array([max(2, v[1] // 8000) for v in wave.files])
    start = n.cumsum() - n
    final = root / "hidden16.npy"
    part = final.with_suffix(".part.npy")
    if final.exists():
        if np.load(final, mmap_mode="r").shape != (n.sum(), 3, 1280):
            raise ValueError("cached shape")
        return
    shape = (int(n.sum()), 3, 1280)
    if not part.exists():
        data = np.lib.format.open_memmap(part, mode="w+", dtype="f2", shape=shape)
        data[:] = np.nan
        data.flush()
    data = np.load(part, mmap_mode="r+")
    if data.shape != shape:
        raise ValueError("stale cache")
    t = time.time()
    run = 0
    for i, (a, k) in enumerate(zip(start, n, strict=True)):
        if np.isfinite(data[a : a + k]).all():
            continue
        if limit and run == limit:
            break
        data[a : a + k] = embeddings(net, wave[i])
        run += 1
        if run in (1, 4) or run % 50 == 0:
            data.flush()
            print(
                p,
                "next",
                i + 1,
                len(n),
                "s/clip",
                round((time.time() - t) / run, 3),
                "GB",
                round(mx.get_peak_memory() / 1e9, 2),
                time.strftime("%T"),
                flush=True,
            )
    data.flush()
    if all(np.isfinite(data[i : i + 1000]).all() for i in range(0, len(data), 1000)):
        part.replace(final)
        print("finished", p, shape, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--assets", type=Path, default=Path("models/omni16"))
    a = ap.parse_args()
    mx.set_cache_limit(260 * 1024**2)
    net = Thinker(a.assets)
    net.w = {k: v for k, v in net.w.items() if k.startswith(A)}
    for p in a.parts:
        make(p, net, a.limit)
