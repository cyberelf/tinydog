"""Count distinct labeled bouts and how errors cluster, on a fixed dev baseline."""

import csv
import numpy as np
from domain14 import RES as PRIOR
from assets18 import RES
from learning import save, report
from clean14 import usable
from learn13 import refs, truth
from fit12 import boundaries


def bouts(events, sep=0.45):
    res = 0
    prev = -np.inf
    for a, b in sorted(events):
        if a > prev + sep:
            res += 1
        prev = max(b, prev)
    return res


def survey(p):
    n = np.array([bouts(r["broad"]) for r in refs(p)])
    g = boundaries(p)[0]
    y = truth(p)
    ok = usable(p)[g]
    with (PRIOR / (p + "_fold14.csv")).open() as f:
        a = np.array(
            [[int(v[k]) for k in ("actual", "decision")] for v in csv.DictReader(f)]
        )
    assert np.array_equal(a[:, 0], y[ok])
    z = np.zeros(len(g), bool)
    z[ok] = a[:, 1]
    out = {}
    for k, keep in {
        "absent": n == 0,
        "one": n == 1,
        "two": n == 2,
        "several": n >= 3,
    }.items():
        u = ok & keep[g]
        q = report(y[u], z[u])
        q["files"] = int((keep & usable(p)).sum())
        q["windows"] = int(u.sum())
        out[k] = q
        print(p, k, q["files"], q["tp"], q["fp"], q["fn"], flush=True)
    return out


if __name__ == "__main__":
    save({p: survey(p) for p in ["cal", "valid"]}, RES / "bouts18.json")
