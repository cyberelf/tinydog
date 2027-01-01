"""Re-use training-only window models under both annotation conventions.

Inference takes neither held-out labels nor a source identity. Home and vocal
scores are generated for every example with exactly the same frozen checkpoints.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE
from fit12 import boundaries

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"

PAIRS = {
    "cat": ("b19_ref", "w19_ref"),
    "lgb": ("b24_ref", "w24_ref"),
    "source": ("b27_full_cat", "w27_full_cat"),
    "speech": ("b29_fusion", "w29more_fusion"),
    "balance": ("b29_speechweight", "w29more_speechweight"),
    "type": ("b31_coupled", "w31more_coupled"),
    "sub": ("b31_aux", "w31more_aux"),
    "boundary": ("b33_signed", "w33more_signed"),
    "attention": ("b39_guard", "w39more_guard"),
    "tracks": ("b39_tracks", "w39more_tracks"),
}


def method(k):
    import fit19
    import fit24
    import train29
    import train31
    import train33
    import train39
    import trees27

    v = int(k[1:3])
    m = {
        19: fit19,
        24: fit24,
        27: trees27,
        29: train29,
        31: train31,
        33: train33,
        39: train39,
    }[v]
    cfg = json.loads((m.RES / (k + ".json")).read_text())["cfg"]
    parts = cfg["parts"]
    if (k[0] == "b" and parts != ["strong"]) or (
        k[0] == "w" and set(parts) != {"room", "animal", "extra"}
    ):
        raise ValueError((k, parts))
    return m.apply


def scores(p, pair):
    return np.column_stack([np.load(CACHE / p / (k + ".npy")) for k in PAIRS[pair]])


def apply(p):
    n = len(boundaries(p)[0])
    for tag, pair in PAIRS.items():
        for k in pair:
            fn = method(k)
            f = CACHE / p / (k + ".npy")
            if not f.exists():
                print(p, k, time.strftime("%T"), flush=True)
                fn(p, k)
        x = scores(p, tag)
        if x.shape != (n, 2) or not np.isfinite(x).all():
            raise ValueError(p)
    print("complete", p, n, len(PAIRS), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("parts", nargs="+")
    torch.set_num_threads(1)
    with torch.inference_mode():
        for p in args.parse_args().parts:
            apply(p)
