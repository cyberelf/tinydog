"""Cache the input of the last ATST/PaSST transformer block, with its real context.
The official head and the final block are not used in this feature pass.
"""

import argparse
import time

import numpy as np
import torch
from backbone import Encoder, spectrum, tokens, transformer
from cache11 import CACHE, index


def width(key):
    return {"atst": 250, "passt": 252}[key]


def raw(p, key):
    n = len(index(p)["chunks"])
    path = CACHE / p / ("penult13_" + key + ".bin")
    return np.memmap(path, dtype="f2", mode="r", shape=(n, width(key), 768))


@torch.inference_mode()
def penult(net, wave):
    x = spectrum(wave, net.key).to(device=net.device, dtype=net.dtype)
    x = tokens(x, net.key, net.w)
    return (
        transformer(x, net.w, net.key, early=True)[:, -width(net.key) :]
        .cpu()
        .numpy()
        .astype("f2")
    )


def extract(p, net, batch=10):
    base = CACHE / p
    out = base / ("penult13_" + net.key + ".bin")
    n = len(index(p)["chunks"])
    size = 2 * width(net.key) * 768
    if out.is_file():
        if out.stat().st_size != size * n:
            raise ValueError("truncated activation cache")
        return
    data = np.memmap(base / "pcm.bin", mode="c", dtype="f", shape=(n, 160000))
    tmp = out.with_suffix(".partial")
    done = tmp.stat().st_size // size if tmp.exists() else 0
    if done > n:
        raise ValueError("wrong source")
    start = time.time()
    with tmp.open("ab") as f:
        f.truncate(done * size)
        for i in range(done, n, batch):
            h = penult(net, data[i : i + batch])
            if not np.isfinite(h).all():
                raise ValueError((p, i))
            h.tofile(f)
            if i % 400 == 0:
                print(net.key, p, i, n, time.strftime("%T"), flush=True)
    assert tmp.stat().st_size == n * size
    tmp.replace(out)
    print(
        "done",
        net.key,
        p,
        round(time.time() - start, 1),
        time.strftime("%T"),
        flush=True,
    )


def ensure(parts, key, device, bs=10):
    if all((CACHE / p / ("penult13_" + key + ".bin")).exists() for p in parts):
        return
    net = Encoder(key, device)
    for p in parts:
        extract(p, net, bs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--key", default="atst", choices=["atst", "passt"])
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    ensure(a.parts, a.key, a.device, a.batch)
