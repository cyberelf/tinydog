"""Measure the local 480 ms view with or without the wider pre-trained view."""

from argparse import ArgumentParser
import sys
from functools import partial
import numpy as np
from short112 import TMP, RES, MODELS, MODES
from cache11 import index
from rolling103 import DEV
from causal104 import raw
from run104 import Setup, main
from score103 import development, grade


def data(p, choice, kind):
    a = np.load(TMP / kind / (p + ".npy"), mmap_mode="r")
    n = np.array([q[1] for q in index(p)["files"]])
    c = (n + 1599) // 1600
    if a.shape != (int(sum(c)), 1565):
        raise ValueError("shape")
    if choice == "short":
        return n, c, a.astype("f")
    m, d, orig = raw(p)
    if not np.array_equal(n, m) or not np.array_equal(d, c):
        raise ValueError("alignment")
    if choice == "pair":
        x = np.column_stack([a, orig])
    elif choice == "tags":
        x = np.column_stack([a[:, :20], orig[:, :20], a[:, :20] - orig[:, :20]])
    else:
        raise ValueError(choice)
    return n, c, x


def direct(p, kind):
    d, _, _ = development(p)
    n, c, q = data(p, "tags", kind)
    if not np.array_equal(n, d.n):
        raise ValueError("grid")
    early = q[:, 2:9].max(1)
    wide = q[:, 22:29].max(1)
    cat = q[:, 9:14].max(1)
    out = dict(
        dog=q[:, 2],
        peak=early,
        contrast=early - 0.3 * cat,
        average=0.5 * (early + wide),
        reliable=np.minimum(early, wide),
        local=0.75 * early + 0.25 * wide,
    )
    grade(d, out, kind + "112", RES, TMP)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--view", choices=MODES, default="norm")
    parser.add_argument("--input", choices=["short", "pair", "tags"])
    parser.add_argument("--direct", nargs="+", choices=DEV)
    a, rest = parser.parse_known_args()
    if a.direct:
        if rest or a.input:
            raise ValueError("arguments")
        for p in a.direct:
            direct(p, a.view)
    else:
        if a.input is None:
            raise ValueError("input")
        sys.argv[1:] = rest
        tag = a.view + "_" + a.input
        cfg = Setup(
            TMP / tag,
            MODELS / tag,
            RES / tag,
            partial(data, kind=a.view, choice=a.input),
        )
        main(cfg)
