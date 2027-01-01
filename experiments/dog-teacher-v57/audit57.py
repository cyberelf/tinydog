"""Before/after paired error counts on single-half and double-half windows."""

import json

import numpy as np
from clean14 import usable
from edge57 import RES
from fit12 import boundaries
from fit57 import labels
from learning import save
from paired16 import flips, rows


def counts(p, name):
    bank = json.loads((RES / "paired.json").read_text())[p]
    y, prior, digest = rows(p)
    if bank["sha256"] != digest:
        raise ValueError("digest")
    g, _ = boundaries(p)
    keep = usable(p)[g]
    c = labels(p, keep)
    y = np.array(y)
    if not np.array_equal(y, c > 0):
        raise ValueError("targets")
    g = g[keep]

    def get(k):
        z = np.array(prior, dtype=bool)
        z[bank["changes"][name + "_" + k + "_single"]["flip"]] ^= True
        return z

    transition = (g[1:] == g[:-1]) & (y[1:] != y[:-1])
    edge = np.r_[transition, False] | np.r_[False, transition]
    out = {}
    for left, right in [
        ("binary", "edge_joint"),
        ("edge_local", "edge_joint"),
        ("edge_local", "edge_sequence"),
        ("scores_joint", "edge_joint"),
    ]:
        a, b = get(left), get(right)
        rec = {}
        for tag, t in {
            "all": y >= 0,
            "one": (c == 1) | (c == 2),
            "both": c == 3,
            "near_negative": (c == 0) & edge,
            "other_negative": (c == 0) & ~edge,
        }.items():
            change = flips(y[t].tolist(), a[t].tolist(), b[t].tolist())
            rec[tag] = {
                "count": int(t.sum()),
                "before": int((a[t] != y[t]).sum()),
                "after": int((b[t] != y[t]).sum()),
                **change,
            }
        out[left + "_to_" + right] = rec
        print(p, left, right, rec["all"], flush=True)
    return out


if __name__ == "__main__":
    save(
        {p: counts(p, n) for p, n in [("cal", "home57"), ("valid", "voice57")]},
        RES / "audit57.json",
    )
