"""Generate and cache several interpret-able rule programs. No evaluation-set labels."""

import time
from pathlib import Path

import numpy as np
from dsp import attach, expand, frames, predict
from grow import grow
from samples import TRAIN, frame_sample, part

FRAME = {
    "fast": (3, 210, 14, 0.23, (9000, 4300, 1000, 2500, 1250)),
    "field": (4, 392, 25, 0.19, (12000, 6400, 2400, 6100, 1600)),
    "calls": (5, 448, 73, 0.155, (12000, 3100, 600, 2400, 650)),
    "deep": (6, 496, 89, 0.145, (12000, 7500, 2000, 4500, 2250)),
}


def frame_bank(name):
    depth, num, seed, rate, plan = FRAME[name]
    f = Path("bank_" + name + ".npy")
    if not f.exists():
        x, y, w = frame_sample(seed, plan)
        rules = grow(x, y, w, depth, num, seed, rate, batch=20500, try_n=48, reg=2.0)
        np.save(f, rules)
    return np.load(f)


def descriptors(keys, stages):
    banks = {name: frame_bank(name) for name in stages}
    for key in keys:
        f = frames(key, 1)
        x = expand(f, 1)
        r = part(key)["right"]
        for name, ns in stages.items():
            acc = np.zeros(len(x), dtype=np.int32)
            start = 0
            for n in sorted(ns):
                assert start < n <= len(banks[name])
                acc += predict(x, banks[name][start:n], FRAME[name][0])
                start = n
                q = np.clip(128 + (acc >> 3), 0, 255).astype("u1")
                temp = np.empty((len(r), 256), dtype="u1")
                attach(temp, q, r)
                np.save(f"aux_{key}_{name}_{n}.npy", temp[:, 240:])
            print("pooled", key, name, time.strftime("%T"), flush=True)
        del x


STAGES = {
    "fast": (24, 65, 130, 210),
    "field": (48, 96, 224, 392),
    "calls": (48, 128, 256, 448),
    "deep": (70, 156, 276, 496),
}
if __name__ == "__main__":
    descriptors(("valid", *TRAIN), STAGES)
