"""Decompose the household clip gate from time classification with fixed thresholds."""

import numpy as np
from agreement28 import reference
from check35 import scene
from clean14 import usable
from damage34 import cues, folds
from diagnose42 import RES
from factor12 import threshold
from learn13 import truth
from learning import report, save
from rank28 import adjust


def trace():
    d, aux = cues("cal"), cues("weak")
    cy = truth("cal", "dog")
    wy = truth("weak", "dog")
    y = truth("cal")
    g = d.g
    local, bound, final = np.full((3, len(y)), np.nan)
    for _, _, tr, te, w, _, risk, a, b in folds("cal", d, aux):
        ca, cb = scene("cal", "anchor", cy, wy, tr, w, risk, d, aux)
        q = adjust(a, ca, False)
        r = adjust(b, cb, False)
        cut = threshold(
            q[tr[g]],
            y[tr[g]],
            np.maximum.reduceat(r, aux.st)[w],
            wy[w],
            r[(w & ~wy)[aux.g]],
        )
        select = te[g]
        local[select] = a[select] - cut
        bound[select] = 1.5 * ca[select] + 0.55 - cut
        final[select] = q[select] - cut
    if not np.allclose(
        np.minimum(local, bound), final, equal_nan=True
    ) or not np.allclose(final, reference("cal"), equal_nan=True, atol=1.0e-6):
        raise ValueError("reference")
    ok = usable("cal")
    use = ok[g]
    blocked = np.maximum.reduceat(bound, d.st) < 0
    unheard = cy & ok & (np.maximum.reduceat(final, d.st) < 0)
    recover = unheard & (np.maximum.reduceat(np.where(y, local, -np.inf), d.st) >= 0)
    out = {}
    for name, u in [("primary", final), ("remove_gate", local)]:
        out[name] = report(y[use], u[use] >= 0)
    masks = {
        "gate": y & (local >= 0) & (bound < 0),
        "timing": y & (local < 0) & (bound >= 0),
        "both": y & (local < 0) & (bound < 0),
    }
    totals = {k: int((u & use).sum()) for k, u in masks.items()}
    if sum(totals.values()) != out["primary"]["fn"]:
        raise ValueError("omission")
    out["omissions"] = totals
    out["missed_files"] = int(unheard.sum())
    out["blocked_positive_files"] = int((cy & blocked & ok).sum())
    out["recoverable_files"] = int(recover.sum())
    out["restored_on_missed"] = int((y & recover[g] & (local >= 0)).sum())
    out["blocked_spurious"] = int((use & ~y & (local >= 0) & (bound < 0)).sum())
    print(out)
    save(out, RES / "gate42.json")
    for j in np.flatnonzero(unheard):
        where = (g == j) & y
        print(
            "local review",
            int(j),
            int(where.sum()),
            round(float(bound[where][0]), 3),
            round(float(local[where].max()), 3),
        )


if __name__ == "__main__":
    trace()
