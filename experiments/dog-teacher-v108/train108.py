"""Use short-context CRNN evidence and optional causal V103/V105 data."""

import argparse
from functools import partial
import sys
import numpy as np
from rolling103 import STEP
from cache11 import index
from short108 import RES, MODELS, TMP, WIDTH
from train105 import read as source105
from run104 import Setup, main


def read(p, condition="atst", tail=5):
    x = np.load(TMP / str(tail) / (p + ".npy"), mmap_mode="r").astype("f")
    n = np.array([r[1] for r in index(p)["files"]])
    c = (n + STEP - 1) // STEP
    if x.shape != (int(c.sum()), WIDTH):
        raise ValueError("layout")
    if condition == "atst":
        return n, c, x
    m, t, z = source105(p, "tags" if condition == "tags" else "joint")
    if not np.array_equal(c, t) or not np.array_equal(n, m):
        raise ValueError("order")
    if condition == "joint":
        a = np.column_stack([x, z])
    elif condition == "tags":
        a = np.column_stack([x[:, :90], z])
    elif condition == "hybrid":
        a = np.column_stack([x[:, :1114], z[:, :945], z[:, 1713:1733]])
    else:
        raise ValueError(condition)
    return n, c, a


def config(which, tail=5):
    tag = which + str(tail)
    return Setup(
        TMP / tag, MODELS / tag, RES / tag, partial(read, condition=which, tail=tail)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument(
        "--input", required=True, choices=["atst", "joint", "tags", "hybrid"]
    )
    ap.add_argument("--tail", type=int, default=5)
    a, argv = ap.parse_known_args()
    sys.argv[1:] = argv
    main(config(a.input, a.tail))
