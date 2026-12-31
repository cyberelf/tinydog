"""Only reconsider windows adjacent to an already confident detection.
No window in a recording without a positive detection can be added by this stage.
"""

import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from cross14 import change
from error14 import gaps
from factor12 import fit, scores
from factor13 import collect
from learn13 import refs
from learning import report, save

from domain14 import RES

MIX = ["w14_mix", "w14_synthetic", "w14_sim"]
CONTROL = ["w14_all", "w14_near", "w14_event"]


def options(z, g):
    # One strong side with an unconfident opposite side signals a likely start or end.
    i = np.arange(len(z))
    pre = np.maximum(0, i - 1)
    post = np.minimum(len(z) - 1, i + 1)
    a = np.where((g[pre] == g) & (i > 0), z[pre], -8.0)
    b = np.where((g[post] == g) & (i < len(z) - 1), z[post], -8.0)
    strong = np.maximum(a, b)
    weak = np.minimum(a, b)
    return (strong >= 0.8) & (weak <= 0.3) & (np.abs(z) <= 2.5)


def update(z, g, pool, rule):
    v = options(z, g)
    out = z.copy()
    x = np.column_stack([z, pool])
    t = scores(x[v], rule["coef"])
    if rule["only_remove"]:
        t = np.minimum(t, z[v])
    out[v] = t
    return out


def compare():
    fields = fold_data()
    cy, wy, y, g, h, ss, fc, fw = fields
    keep = fc[g] >= 0
    weak = fw[h] >= 0
    held = {}
    rules = {}
    table = {}
    for k, items in {"real": CONTROL, "extra": MIX, "joint": CONTROL + MIX}.items():
        table[k] = (items, collect("cal", items), collect("weak", items))

    def examine(f, k, z, t, c, w):
        if k != "conditional_bounded":
            return
        for name, (items, u, v) in table.items():
            # The outer fold never contributes to fitting the correction or to picking edges.
            train = c[g] & options(z, g)
            x = np.column_stack([z, u])
            prior = np.zeros(x.shape[1])
            prior[0] = 1.0
            beta = fit(x[train], y[train], np.ones(int(train.sum())), prior, 0.042)
            for only in (False, True):
                key = name + ("_veto" if only else "_edge")
                spec = dict(items=items, only_remove=only, coef=beta.tolist())
                if f == -1:
                    rules[key] = spec
                else:
                    a, b = held.setdefault(
                        key, (np.full(len(g), np.nan), np.full(len(h), np.nan))
                    )
                    a[fc[g] == f] = update(z, g, u, spec)[fc[g] == f]
                    b[fw[h] == f] = update(t, h, v, spec)[fw[h] == f]

    base = {}
    result = evaluate(FILE, TIME + TIMES["full"], fields, base, examine)
    tag = "conditional_bounded"
    z, t, _ = base[tag]
    ref = z >= 0
    overlap, gap = gaps(refs("cal"), g, np.flatnonzero(np.r_[True, np.diff(g) != 0]))
    start = np.flatnonzero(np.r_[True, np.diff(h) != 0])
    held = {"base": (z, t), **held}
    out = {}
    for name, (a, b) in held.items():
        assert np.array_equal(keep, np.isfinite(a)) and np.array_equal(
            weak, np.isfinite(b)
        )
        q = a >= 0
        metrics = report(y[keep], q[keep])
        w = report(wy[fw >= 0], np.maximum.reduceat(b, start)[fw >= 0] >= 0)
        delta = change(y[keep], ref[keep], q[keep])
        diag = dict(
            edge_fp=int((q & ~y & (gap <= 0.5)).sum()),
            short_fn=int((~q & y & keep & (overlap <= 0.35)).sum()),
            empty_fp=int((q & ~cy[g]).sum()),
            negative_windows=int(((b >= 0) & ~wy[h]).sum()),
        )
        assert np.array_equal(
            np.maximum.reduceat(ref, np.flatnonzero(np.r_[True, np.diff(g) != 0])),
            np.maximum.reduceat(q, np.flatnonzero(np.r_[True, np.diff(g) != 0])),
        )
        print(
            name, metrics["tp"], metrics["fp"], metrics["fn"], diag, delta, flush=True
        )
        out[name] = dict(
            cal=metrics, weak=w, change=delta, errors=diag, correction=rules.get(name)
        )
    assert out["base"]["cal"] == result[tag]["cal"]
    save(dict(base=result[tag]["rule"], options=out), RES / "edge14.json")


if __name__ == "__main__":
    compare()
