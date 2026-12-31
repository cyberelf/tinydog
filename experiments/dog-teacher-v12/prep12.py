"""Derive all V11 intermediate inputs from audio-only features."""

import sys
import time

import torch
from apply11 import features
from halfgrid import make

if __name__ == "__main__":
    torch.set_num_threads(2)
    for part in sys.argv[1:]:
        features(part, ["basic", "compact", "instant", "additional"])
        print(part, "window", time.strftime("%T"), flush=True)
        for s in ("tag", "wide", "yam", "repr"):
            make(part, s)
            print(part, "grid", s, time.strftime("%T"), flush=True)
