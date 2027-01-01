"""Compare recent activity, shorter impulses and scene support in a causal clip."""

import argparse
import numpy as np
from rolling103 import DEV
from short108 import TMP, RES
from score103 import development, grade


# The raw ten-class head is in the order used in V6/evidence.py. V11 reorders
# its own cache to put dog first. This shorter-context cache retains raw order.
DOG = 4
CAT = 2


def from_array(x):
    if x.ndim != 2 or x.shape[1] != 90:
        raise ValueError("width")
    h = x[:, :30].reshape(-1, 3, 10)
    t = x[:, 30:].reshape(-1, 3, 20)
    peak, near, all = h[:, :, DOG].T
    c = h[:, 1, CAT]
    b = t[:, 1, :7].max(1)
    return dict(
        peak=peak,
        near=near,
        all=all,
        cat=near - 0.28 * c,
        mix=0.5 * near + 0.5 * peak,
        detail=b,
        contrast=0.7 * near + 0.3 * b - 0.18 * c,
        joint=0.55 * peak + 0.15 * all + 0.30 * b,
    )


def verify_order():
    z = np.arange(90, dtype="f").reshape(1, -1)
    a = from_array(z)
    if [float(a[k][0]) for k in ["peak", "near", "all", "detail"]] != [
        4.0,
        14.0,
        24.0,
        56.0,
    ] or not np.isclose(a["cat"][0], 14 - 0.28 * 12):
        raise ValueError("raw class order")


def sources(p, tail):
    x = np.load(TMP / str(tail) / (p + ".npy"), mmap_mode="r")[:, :90].astype("f")
    verify_order()
    return from_array(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=DEV)
    ap.add_argument("--tail", type=int, default=5)
    a = ap.parse_args()
    for p in a.parts:
        d, _, _ = development(p)
        grade(
            d,
            sources(p, a.tail),
            "direct108t" + str(a.tail),
            RES,
            TMP,
            cuts=np.arange(-12.0, 12.1, 0.25),
        )
