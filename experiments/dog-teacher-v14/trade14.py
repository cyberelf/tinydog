"""Threshold-only development diagnostics. Never export these oracle operating points as policy."""

from pathlib import Path

import numpy as np
from fit12 import boundaries
from learn13 import truth
from learning import save

from domain14 import RES


def trade(y, z):
    order = np.argsort(-z, kind="stable")
    n = np.r_[np.flatnonzero(np.diff(z[order]) != 0) + 1, len(z)]
    tp = np.cumsum(y[order])[n - 1]
    p = tp / n
    r = tp / y.sum()

    def row(metric, idx):
        loc = np.where(idx)[0]
        if not len(loc):
            return None
        i = loc[np.argmax(metric[loc])]
        return dict(
            precision=float(p[i]),
            recall=float(r[i]),
            tp=int(tp[i]),
            fp=int(n[i] - tp[i]),
            fn=int(y.sum() - tp[i]),
        )

    return dict(
        max_min=row(np.minimum(p, r), n > 0),
        p_at_r95=row(p, r >= 0.95),
        r_at_p95=row(r, p >= 0.95),
    )


def compare(part):
    z = np.load(Path("domain14") / (part + "_fold.npy"))
    keep = np.isfinite(z)
    g, st = boundaries(part)
    y = truth(part)
    present = np.maximum.reduceat(y, st)
    a = trade(y[keep], z[keep])
    b = trade(y[keep & present[g]], z[keep & present[g]])
    print(part, a, b["p_at_r95"], flush=True)
    return dict(window=a, perfect_clip_veto=b)


if __name__ == "__main__":
    save({p: compare(p) for p in ("cal", "valid")}, RES / "trade14.json")
