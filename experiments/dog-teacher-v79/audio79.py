"""Build audio-only caches under generic names. No final classifier or label join."""

import argparse
import sys
import time
from pathlib import Path

import torch
from cache11 import CACHE, index
from check67 import isolate
from fit12 import boundaries
from lock72 import forbid
from run68 import prepare

TASKS = {"fresh": ("home", 997), "test": ("voice", 345), "external": ("home", 820)}


def anonymous(raw):
    return "masked79_" + raw


def screen(raw):
    tag = anonymous(raw)
    if not (CACHE / tag).exists():
        isolate(raw, tag)
    meta = index(raw)
    meta["files"] = [["clip.wav", *f[1:]] for f in meta["files"]]
    if index(tag) != meta or len(meta["files"]) != TASKS[raw][1]:
        raise ValueError("manifest")
    return tag


def encode(raw, assets, v8, device):
    p = screen(raw)
    branch = TASKS[raw][0]
    sys.addaudithook(forbid)
    print("prepare", p, branch, time.strftime("%T"), flush=True)
    prepare(p, branch, assets, v8, device)
    if branch == "voice":
        from base55 import RECIPES, infer
        from coarse21 import features

        features(p, 2)
        for key in RECIPES:
            infer(p, "b55", key)
    g, st = boundaries(p)
    print("ready", p, len(st), len(g), time.strftime("%T"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", choices=TASKS)
    parser.add_argument("--v8", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--assets", type=Path, default=Path("models"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    encode(args.raw, args.assets, args.v8, args.device)
