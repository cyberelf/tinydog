"""Switch on the model's own predicted runs, never on reference bout counts."""

import argparse
import numpy as np
from clean14 import usable
from cross14 import change
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from assets18 import RES
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from gated15 import REFERENCE, PRESENCE
from voicegate13 import estimate


def get(p, local):
    bank = {}
    if p == "valid":
        opt = estimate(PRESENCE, REFERENCE + local, capture=bank)["conditional_soft"]
        z = bank["conditional_soft"].mean(0)
    else:
        opt = evaluate(FILE, TIME + TIMES["full"] + local, fold_data(), capture=bank)[
            "conditional_bounded"
        ]
        z = bank["conditional_bounded"][0]
    return opt["rule"], z


def styles(z, q, g, st):
    # Standard 0.5s step, so adjacent positive windows can describe the same call.
    a = z >= 0
    alive = q >= 0
    first = np.r_[True, g[1:] != g[:-1]]
    last = np.r_[g[1:] != g[:-1], True]
    left = (~first) & np.r_[False, a[:-1]]
    right = (~last) & np.r_[a[1:], False]
    nr = np.add.reduceat((a & ~left).astype(int), st)[g]
    nc = np.add.reduceat((alive & (first | ~np.r_[False, alive[:-1]])).astype(int), st)[
        g
    ]
    maximum = np.maximum.reduceat(z, st)[g]
    hits = np.add.reduceat(a.astype(int), st)[g]
    one = (nr == 1) & (nc == 1)
    anyhit = nr > 0
    short = one & (hits <= 4)
    edge = left | right
    nearby = one & edge
    strong = one & (maximum >= 1.0)
    best = np.maximum(z, q)
    return dict(
        reference=z,
        alternate=q,
        one=np.where(nr == 1, q, z),
        one_both=np.where(one, q, z),
        extend=np.where(nearby, best, z),
        isolated=np.where(short, best, z),
        confirmed=np.where(strong & edge, best, z),
        anchor=np.where(anyhit & edge, best, z),
        align=np.where(one, 0.35 * z + 0.65 * q, z),
        one_or_none=np.where((nr <= 1) & (nc <= 1), q, z),
    )


def run(name, p, heads, base):
    g, st = boundaries(p)
    use = usable(p)[g]
    y = truth(p)
    original, z = get(p, base)
    alternate, q = get(p, base + heads)
    assert np.array_equal(use, np.isfinite(z)) and np.array_equal(use, np.isfinite(q))
    out = {}
    for k, v in styles(z, q, g, st).items():
        m = report(y[use], v[use] >= 0)
        d = change(y[use], z[use] >= 0, v[use] >= 0)
        out[k] = dict(oof=m, change=d)
        print(
            k,
            m["tp"],
            m["fp"],
            m["fn"],
            "%.2f %.2f" % (100 * m["precision"], 100 * m["recall"]),
            *[d[t] for t in ("fixed_fp", "fixed_fn", "incorrect_fp", "incorrect_fn")],
            flush=True,
        )
    save(
        dict(part=p, reference=original, alternate=alternate, results=out),
        RES / (name + ".json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("heads", nargs="+")
    ap.add_argument("--base", nargs="+", default=[])
    a = ap.parse_args()
    run(a.name, a.part, a.heads, a.base)
