"""Cache only the frozen, general-purpose AudioSet representations for fitting new decoders."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from backbone import Encoder
from prep import pcm


def run(name, parts, dev):
    enc = Encoder(name, dev)
    for key in parts:
        p = Path(f"general_{name}_{key}.npy")
        if p.exists():
            continue
        x = np.array(pcm(key))
        y = np.empty((len(x), 250, 788), dtype="f2")
        for j in range(0, len(x), 16):
            y[j : j + 16] = enc(x[j : j + 16])
            if j % 480 == 0:
                print(key, name, j, time.strftime("%T"), flush=True)
        with p.with_suffix(".new").open("wb") as h:
            np.save(h, y)
        p.with_suffix(".new").replace(p)
        print(key, name, "saved", time.strftime("%T"), flush=True)
        del x, y


if __name__ == "__main__":
    torch.set_num_threads(3)
    for name in ["atst", "passt"]:
        run(name, sys.argv[2:], sys.argv[1])
