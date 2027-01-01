"""Channel-held-out calibration of two audio encoders and changes to V76."""

import numpy as np
from asset85 import RES, ROOT
from blend76 import STORE as ANCHOR
from cells25 import layout
from fit12 import boundaries
from grade83 import adjust, oof
from learn13 import truth
from learning import report, save
from probe85 import TMP
from record16 import Record
from uncertainty19 import run


def inputs():
    out = {}
    for model in ("small", "af"):
        with np.load(TMP / (model + ".npz")) as f:
            for key, idx in [
                ("all", [0, 1, 2, 3]),
                ("early", [0, 1]),
                ("late", [2, 3]),
                ("middle", [1, 2]),
            ]:
                out[model + "_" + key] = tuple(
                    f[k][:, idx].mean(1) for k in ("window", "scene")
                )
    out["mean"] = tuple(
        (x + y) * 0.5 for x, y in zip(out["small_all"], out["af_all"], strict=True)
    )
    return out


def grade():
    p = "valid"
    y = truth(p)
    cy = truth(p, "dog")
    g, st = boundaries(p)
    n = layout(p)[1]
    vals, cuts = oof(inputs(), y, cy, g)
    with np.load(ANCHOR / (p + ".npz")) as f:
        z = f["either"]
    candidates = {"v76": z}
    pairs = []
    for key, (x, s) in vals.items():
        for name, a in adjust(z, x, s, g, n).items():
            k = key + "_" + name
            candidates[k] = a
            if key in ("small_all", "af_all", "mean") and name in (
                "local",
                "scene",
                "pair",
                "confirm",
                "targeted",
                "brief",
            ):
                pairs.append((p, "v76", k))
    pairs.extend(
        (p, "small_all_single", k + "_single")
        for k in ("af_all", "af_early", "af_late", "mean")
    )
    out = {}
    for k, r in candidates.items():
        if not np.isfinite(r).all():
            raise ValueError("score")
        m = report(y, r >= 0)
        out[k] = dict(windows=m, files=report(cy, np.maximum.reduceat(r, st) >= 0))
        print(k, m["tp"], m["fp"], m["fn"], flush=True)
    save(out, RES / "valid85.json")
    save(cuts, RES / "cuts85.json")
    rec = Record(ROOT)
    for k, z in candidates.items():
        rec.put(p, k, z, ["valid85", k, "windows"])
    rec.finish()
    run(ROOT, pairs, "intervals85")
    np.savez(TMP / "changes.npz", **candidates)


if __name__ == "__main__":
    grade()
