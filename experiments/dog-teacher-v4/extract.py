"""Cache frozen frame embeddings, one 250-frame sequence per 10 s of audio."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from backbone import NAMES, Encoder
from prep import pcm


def extract(net, key, batch=16):
    name = net.key + "_" + key
    x = pcm(key)
    tic = time.time()
    path = Path(name + ".npy")
    out = np.lib.format.open_memmap(
        path.with_suffix(".part"), "w+", "float16", (len(x), 250, 768 + len(NAMES))
    )
    for i in range(0, len(x), batch):
        out[i : i + batch] = net(np.array(x[i : i + batch]))
        if not i % (batch * 20):
            print(
                name,
                i,
                len(x),
                round(time.time() - tic, 1),
                time.strftime("%T"),
                flush=True,
            )
    out.flush()
    del out
    path.with_suffix(".part").replace(path)
    print("done", name, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sets", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--encoders", nargs="+", default=["atst", "passt"])
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(4)
    for k in args.encoders:
        net = Encoder(k, args.device)
        for part in args.sets:
            extract(net, part, args.batch)
