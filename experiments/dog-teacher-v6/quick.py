"""Summarize training and dev only. Clip scores pool all complete windows of the same file."""

from pathlib import Path

import numpy as np
from metrics import choose
from prep import metadata
from train import reference


def collapse(v, f, mode="max"):
    u, r = np.unique(f, return_inverse=True)
    z = np.full(len(u), -1.0e8)
    np.maximum.at(z, r, v)
    return z


def check(part):
    m = metadata(part)
    y = reference(part).max(1).astype(bool)
    r, s, _ = m["ix"].T
    names = m["paths"][r]
    cy = collapse(y, names) > 0
    print(part, len(y), y.sum(), len(cy), cy.sum())
    d = np.load(f"legacy_raw_{part}.npz")

    def score(name, v):
        a = choose(v, y)
        b = choose(collapse(v, names), cy)
        print(
            name,
            *[
                round(x, 4)
                for x in [
                    a["best_f1"],
                    a["balanced"],
                    a["ap"],
                    a["threshold"],
                    b["best_f1"],
                    b["balanced"],
                    b["threshold"],
                ]
            ],
        )

    for k in ("v4", "v5"):
        score(k, d[k][r, s])
    s0 = (0.55 * d["v4"] + 0.45 * d["v5"])[r, s]
    score("v45", s0)
    for p in ("atst", "passt", "beats"):
        fn = Path(f"{p}_raw_{part}.npz")
        if not fn.exists():
            continue
        a = np.load(fn)[p][:, :, 4]
        t = (np.arange(a.shape[1]) + 0.5) * 10 / a.shape[1]
        s1 = np.stack(
            [a[:, (t >= j / 2 - 0.04) & (t < j / 2 + 1.04)].max(-1) for j in range(19)],
            1,
        )[r, s]
        score(p, s1)
        score(p + "blend", s0 + 0.4 * s1)


if __name__ == "__main__":
    for k in ("cal", "valid"):
        check(k)
