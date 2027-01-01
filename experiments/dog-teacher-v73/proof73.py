"""Proof of alignment, recording isolation, and a check of what can be corrected."""

import numpy as np
from clean14 import usable
from compare73 import edges, variants
from edges73 import RES, STORE, TRAIN, anchors
from fit12 import boundaries
from learn13 import truth
from learning import save


def check_training(p):
    g, st = boundaries(p)
    y = truth(p)
    u = usable(p)
    mask, inside, side, _ = edges(y.astype("f") - 0.5, g)
    mask &= u[g]
    expected = np.flatnonzero(mask)
    a = anchors(p, True)
    b = a[a[:, 1] % 5 == 0]
    ix = st[b[:, 0]] + b[:, 1] // 5
    if not np.array_equal(ix, expected):
        raise ValueError("position")
    for v, z in [
        (b[:, 4], y[mask]),
        (b[:, 3] < 0, side[mask]),
        (b[:, 5] > 0, ~inside[mask]),
    ]:
        if not np.array_equal(v, z):
            raise ValueError("time direction or reference")
    return {"count": len(ix), "active": int(y[mask].sum()), "all": len(a)}


def proof():
    rng = np.random.default_rng(738)
    data = {}
    for p in TRAIN:
        data[p] = check_training(p)
    # All inference layouts must be independent of the labels.
    for p in ["valid", "cal", "weak"]:
        a = anchors(p)
        if (a[:, 4] != -1).any():
            raise ValueError("supervision in queries")
        z = np.load(STORE / ("oof_" + p + ".npy"))
        g, st = boundaries(p)
        if not np.array_equal(np.isfinite(z), usable(p)[g]):
            raise ValueError("coverage")
        d = {k: rng.standard_normal((len(z), 2)) for k in ("on_grid", "dense")}
        m = rng.standard_normal((len(z), 2))
        tests = variants(z, g, d, m)
        # Evaluate every third file separately, covering short and long recordings.
        for i in range(0, len(st), 3):
            sel = g == i
            trial = variants(z[sel], g[sel], {k: v[sel] for k, v in d.items()}, m[sel])
            for k, x in trial.items():
                if not np.array_equal(tests[k][sel], x, equal_nan=True):
                    raise ValueError("cross-clip effect")
        data[p] = dict(windows=len(z), comparisons=len(trial) * len(st[::3]))
    save(data, RES / "proof73.json")
    print(data, flush=True)


if __name__ == "__main__":
    proof()
