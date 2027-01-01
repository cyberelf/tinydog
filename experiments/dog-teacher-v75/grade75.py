"""Compare predictions and changes to the V68 baseline on the same recordings."""

import numpy as np
from clean14 import usable
from edges73 import STORE as EDGE
from fit12 import boundaries
from grade74 import calibrate
from islands75 import RES, ROOT, STORE
from learn13 import truth
from learning import report, save
from record16 import Record
from uncertainty19 import run


def load(p):
    with np.load(STORE / (p + ".npz")) as f:
        return {k: f[k] for k in f.files}


def candidates(z, d, g):
    out = {"anchor": z, **d}
    for k, v in d.items():
        out["add_" + k] = z + 0.30 * v
        if k in ("average", "scores"):
            continue
        base = d["average"] if k.endswith(("prob", "prior")) else d["scores"]
        delta = (v - base).clip(-3.0, 3.0)
        out["delta_" + k] = z + 0.35 * delta
        # Only revise groups of two or more disagreements, in the same direction.
        current = z >= 0
        propose = v >= 0
        need = propose != current
        link = (g[1:] == g[:-1]) & need[1:] & need[:-1] & (current[1:] == current[:-1])
        together = np.r_[False, link] | np.r_[link, False]
        out["run_" + k] = np.where(together, z + 0.6 * v, z)
    return out


def grade():
    writer = Record(ROOT)
    tests = []
    for main in ("valid", "cal"):
        for p, d in calibrate(main, load):
            g, st = boundaries(p)
            ok = usable(p)
            small = p == "weak"
            y = truth(p, "dog" if small else "broad")
            z = np.load(EDGE / ("oof_" + p + ".npy"))
            out = {}
            values = {}
            for k, x in candidates(z, d, g).items():
                if not np.array_equal(np.isfinite(x), ok[g]):
                    raise ValueError("coverage")
                val = np.maximum.reduceat(x, st) if small else x
                use = ok if small else ok[g]
                r = report(y[use], val[use] >= 0)
                values[k] = val
                out[k] = dict(metrics=r)
                if small:
                    out[k]["fp_windows"] = int(((x >= 0) & (ok & ~y)[g]).sum())
                if k in (
                    "anchor",
                    "scores",
                    "average",
                    "main",
                    "mixture",
                    "diverse",
                    "main_prob",
                    "delta_mixture",
                    "run_mixture",
                    "add_mixture",
                ):
                    print(
                        p,
                        k,
                        r["tp"],
                        r["fp"],
                        r["fn"],
                        out[k].get("fp_windows", ""),
                        flush=True,
                    )
                if k in ("anchor", "scores", "average"):
                    continue
                if k in d:
                    a = "average" if k.endswith(("prob", "prior")) else "scores"
                else:
                    a = "anchor"
                tests.append((p, a, k))
            save(out, RES / (p + "75.json"))
            for k, x in values.items():
                writer.put(p, k, x, [p + "75", k, "metrics"])
    writer.finish()
    run(ROOT, tests, "intervals75")


if __name__ == "__main__":
    grade()
