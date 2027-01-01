"""Compare a 1.28-second causal view, a combined 2.68-second detector and the V104 control."""

import argparse
import sys
from functools import partial

import numpy as np
from cache11 import index
from rolling103 import STEP
from rolling105 import TMP, RES, MODELS
from causal104 import raw
from run104 import Setup, main


def read(p, condition="ced"):
    x = np.load(TMP / (p + ".npy"), mmap_mode="r")
    n = np.array([r[1] for r in index(p)["files"]])
    c = (n + STEP - 1) // STEP
    if x.shape != (int(c.sum()), 1713):
        raise ValueError("tick mapping")
    ls = 59
    if condition == "ced":
        z = x.astype("f")
    elif condition == "joint":
        m, sz, y = raw(p)
        if not np.array_equal(m, n) or not np.array_equal(sz, c):
            raise ValueError("order")
        z = np.column_stack([x, y])
    elif condition == "tags":
        m, sz, y = raw(p)
        if not np.array_equal(m, n) or not np.array_equal(sz, c):
            raise ValueError("order")
        z = np.column_stack([x[:, : 3 * ls], y[:, :20]])
    else:
        raise ValueError(condition)
    return n, c, z


def config(which):
    for root in (TMP, MODELS):
        (root / which).mkdir(exist_ok=True, parents=True)
    return Setup(
        TMP / which, MODELS / which, RES / which, partial(read, condition=which)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", required=True, choices=["ced", "joint", "tags"])
    a, other = parser.parse_known_args()
    sys.argv[1:] = other
    main(config(a.input))
