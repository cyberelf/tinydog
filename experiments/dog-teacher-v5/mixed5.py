"""Generate the training-only augmentations and their hidden states in memory."""

import argparse
import gc
import time

import numpy as np
import prep
import torch
from front5 import ENCODERS, Front
from learn5 import fit, load_valid, read

EXTRA = ["room", "mix", "cats", "extra"]


def new_inputs():
    for name in EXTRA + ["gain", "cal"]:
        prep.MEMORY[name] = None
    prep.domestic("real")
    del prep.MEMORY["cal"]
    prep.augment()
    del prep.MEMORY["gain"]


def data(enc, device):
    net = Front(enc, device)
    pool = {}
    for k in EXTRA:
        x = prep.pcm(k)
        print("encode", enc, k, len(x), time.strftime("%T"), flush=True)
        for j in range(0, len(x), 16):
            u = net(np.array(x[j : j + 16]))
            if j == 0:
                pool[k] = np.empty((len(x), *u.shape[1:]), dtype=np.float16)
            pool[k][j : j + len(u)] = u
    del net
    return read(enc, ["train", *EXTRA], pool)


def main(a):
    torch.set_num_threads(4)
    new_inputs()
    for enc in a.encoders:
        dev = load_valid(enc)
        train = data(enc, a.device)
        for style in a.styles:
            fit(enc, style, train, dev, a.device)
        del train, dev
        gc.collect()
        if a.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=ENCODERS)
    p.add_argument("--styles", nargs="+", default=["tune", "fixed", "plain", "home"])
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
