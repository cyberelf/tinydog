"""Recover individual sound types from V6's frozen frame heads."""

import numpy as np
from backbone import Encoder
from multidata import scan


class Tags:
    def __init__(self, key, device):
        self.enc = Encoder(key, device)

    def aligned(self, w):
        a = self.enc(w)[:, :, -20:].astype("f")
        # Each 40 ms frame belongs to a window when its centre lies in [start,end).
        t = (np.arange(250) + 0.5) * 0.04
        return np.stack(
            [a[:, (t >= s) & (t < s + 1)].max(1) for s in np.arange(19) * 0.5], axis=1
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("parts", nargs="+")
    opt = ap.parse_args()
    for key in ("atst", "passt"):
        a = Tags(key, opt.device)
        for part in opt.parts:
            scan(a, part, key, 16)
