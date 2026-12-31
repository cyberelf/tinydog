"""Compare reference coverage on the weak *development* subset only.

The official file label remains primary. Do not infer truth in unlabeled
windows of a positive recording even if an auxiliary label is available.
"""

import numpy as np
from devscore12 import adjust, mix
from fit12 import RES, boundaries, info, lab, read
from gate11 import split
from learning import report, save


def folded(table, name):
    r = table["rules"][name]
    k = next(key for key in table["gates"] if name.startswith(key + "_"))
    c = r["rule"]
    cy, wy = lab("cal", "dog"), lab("weak", "dog")
    cuts = r["thresholds"]
    out = {}
    for p, y in [("cal", cy), ("weak", wy)]:
        g, st = boundaries(p)
        local = mix(p, c["local"])
        gate = mix(p, c["scene"])
        f = split(y)
        z = np.full(len(g), np.nan)
        for j, shift in enumerate(table["gates"][k]["folds"]):
            use = f[g] == j
            z[use] = adjust(local[use], gate[g[use]] - shift, c["style"]) - cuts[j]
        assert np.isfinite(z).all()
        out[p] = z
    return out


def compare(name):
    table = read(name)
    key = table["primary"]
    z = folded(table, key)
    v = lab("weak", "dog")
    add = np.array([bool(r["broad"]) for r in info("weak")])
    g, st = boundaries("weak")
    fired = z["weak"] >= 0
    file = np.maximum.reduceat(fired, st)
    weak = report(v, file)
    assert all(table["rules"][key]["weak"][k] == q for k, q in weak.items())
    cal = report(lab("cal", "broad"), z["cal"] >= 0)
    assert all(table["rules"][key]["cal"][k] == q for k, q in cal.items())
    result = dict(
        name=key,
        cal=cal,
        weak=weak,
        combined=report(v | add, file),
        official=int(v.sum()),
        additional=int((~v & add).sum()),
        alerts_extra=int((file & ~v & add).sum()),
        negative_windows=int((fired & ~v[g]).sum()),
        other_negative_windows=int((fired & ~(v | add)[g]).sum()),
    )
    save(result, RES / (name + "_weakcheck.json"))
    print(name, result, flush=True)
    return result


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        compare(name)
