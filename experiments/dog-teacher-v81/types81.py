"""Diagnostic for the two Barkopedia event labels, validation only."""

from pathlib import Path

import numpy as np
from blend76 import STORE
from cache11 import index
from fit12 import boundaries
from folds78 import write
from learn13 import truth
from prep import anno
from review81 import RES
from targets import wins


def main():
    p = "valid"
    files = index(p)["files"]
    g, st = boundaries(p)
    a, b = [
        np.concatenate([wins(t[Path(f).name], n) for f, n, *_ in files])
        for t in [anno(p, tags=[j]) for j in ("dog", "dog_noise")]
    ]
    if not np.array_equal(a | b, truth(p)):
        raise ValueError("labels")
    brief = np.array([n <= 64000 for _, n, *_ in files])[g]
    out = {}
    with np.load(STORE / "valid.npz") as s:
        for name in ("anchor", "either"):
            z = s[name] >= 0
            silent = ~np.maximum.reduceat(z, st)[g]
            details = {}
            for label, scope in [
                ("dog", a & ~b),
                ("dog_noise", b & ~a),
                ("both", a & b),
            ]:
                miss = scope & ~z
                vals = [
                    scope,
                    miss,
                    miss & brief,
                    scope & silent,
                    scope & silent & brief,
                ]
                details[label] = dict(
                    zip(
                        ["count", "miss", "brief_miss", "silent", "brief_silent"],
                        [int(m.sum()) for m in vals],
                        strict=True,
                    )
                )
            assert sum(d["miss"] for d in details.values()) == int(((a | b) & ~z).sum())
            out[name] = details
            print(name, details)
    write(RES / "labels81.json", out)


if __name__ == "__main__":
    main()
