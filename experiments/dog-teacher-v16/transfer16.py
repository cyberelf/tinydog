"""Evaluate acoustic transfer with matched channel folds or linked domestic folds."""

import argparse
from assets16 import RES
import aggregate14
import gated15


def compare(part, name, taps, extra=False):
    if part == "valid":
        gated15.RES = RES
        for t in taps:
            gated15.SETS[t] = (["v16_" + t], ["b16_" + t])
        gated15.compare(name, taps + ["speech"])
    elif part == "cal":
        aggregate14.RES = RES
        file = ["s16_" + t for t in taps]
        local = ["w16_" + t for t in taps]
        if extra:
            file += [kind + t for t in taps for kind in ("s16_plus_", "s16_other_")]
        aggregate14.compare(name, [], ["full"], file, local)
    else:
        raise ValueError(part)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("name")
    ap.add_argument("taps", nargs="+", choices=["a12", "a23", "a32"])
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    compare(a.part, a.name, a.taps, a.extra)
