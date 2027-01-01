"""Separate the effect of a new encoder from supervised post-training."""

import argparse
import numpy as np
from rolling103 import DEV
from rolling105 import TMP, RES
from score103 import development, grade


def views(part):
    v = (
        np.load(TMP / (part + ".npy"), mmap_mode="r")[:, :177]
        .reshape(-1, 3, 59)
        .astype("f")
    )
    d = v[:, :, :7].max(2)
    cat = v[:, :, 7:10].max(2)
    return dict(
        dog=v[:, 0, 0],
        last=d[:, 2],
        mean=d[:, 0],
        recent=d[:, 1],
        blend=0.5 * d[:, 0] + 0.5 * d[:, 1],
        species=d[:, 1] - 0.30 * cat[:, 1],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", choices=DEV, nargs="+")
    for p in ap.parse_args().parts:
        d, _, _ = development(p)
        grade(d, views(p), "basic105", RES, TMP, cuts=np.arange(-14.0, 9.0, 0.25))
