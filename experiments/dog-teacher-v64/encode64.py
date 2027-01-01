"""No annotations are consulted when generating dense acoustic features."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from metal64 import Network
from model64 import WORDS, load, prompts

COUNT = 156
SIZE = (1 + COUNT) * len(WORDS)


def read(p):
    n = len(index(p)["chunks"])
    f = CACHE / p / "doom64.bin"
    if f.stat().st_size != n * SIZE * 2:
        raise ValueError("incomplete")
    u = np.memmap(f, mode="r", dtype="f2", shape=(n, COUNT + 1, len(WORDS)))
    return u[:, :COUNT], u[:, COUNT]


def process(net, p, batch):
    f = CACHE / p / "doom64.bin"
    if f.is_file():
        read(p)
        return
    x = np.memmap(CACHE / p / "pcm.bin", dtype="f", mode="c").reshape(-1, 160000)
    if len(x) != len(index(p)["chunks"]):
        raise ValueError("grid")
    start = time.time()
    t = f.with_suffix(".partial")
    with t.open("ab") as dest:
        pos = dest.tell() // (SIZE * 2)
        if dest.tell() != pos * SIZE * 2 or pos > len(x):
            raise ValueError("partial")
        for i in range(pos, len(x), batch):
            a, b = net.predict(x[i : i + batch])
            data = np.concatenate([a, b[:, None]], 1).astype("f2")
            if (
                data.shape != (len(a), COUNT + 1, len(WORDS))
                or not np.isfinite(data).all()
            ):
                raise ValueError("score")
            data.tofile(dest)
            if (i - pos) % (batch * 20) == 0 or i + batch >= len(x):
                print(
                    p,
                    min(i + batch, len(x)),
                    len(x),
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    t.replace(f)
    read(p)


if __name__ == "__main__":
    import mlx.core as mx

    mx.set_cache_limit(300 * 1024 * 1024)
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(1)
    q = prompts(a.assets)
    net = Network(*load(a.assets), q, True)
    for p in a.parts:
        process(net, p, a.batch)
