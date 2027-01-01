"""Preserve the V68 folds. The structured scores were fitted only to training audio."""

import numpy as np
from chain74 import RES, ROOT, STORE
from clean14 import usable
from edges73 import STORE as EDGE
from fit12 import boundaries
from learn13 import truth
from learning import report, save, threshold
from rank28 import splits
from record16 import Record
from uncertainty19 import run


def load(p):
    with np.load(STORE / (p + ".npz")) as f:
        return {k: f[k] for k in f.files}


def calibrate(p, reader=load):
    voice = p == "valid"
    g, st = boundaries(p)
    w = None if voice else reader("weak")
    wg = None if voice else boundaries("weak")[0]
    y = truth(p)
    z = reader(p)
    cv = splits(p)
    out = {}
    for key, s in z.items():
        a = np.full((len(cv), len(g)), np.nan)
        if not voice:
            b = np.full(len(wg), np.nan)
        for i, (fc, fw) in enumerate(cv):
            for j in range(5):
                tr = ((fc >= 0) & (fc != j))[g]
                te = (fc == j)[g]
                cut = threshold(s[tr], y[tr])[0]
                a[i, te] = s[te] - cut
                if not voice:
                    mask = (fw == j)[wg]
                    b[mask] = w[key][mask] - cut
        out[key] = a.mean(0)
        if not voice:
            w[key] = b
    yield p, out
    if not voice:
        yield "weak", w


def choices(anchor, d):
    out = {"anchor": anchor, **d}
    for key, z in d.items():
        out["add_" + key] = anchor + 0.3 * z
        if key not in ("average", "independent"):
            t = (z - d["independent"]).clip(-3.0, 3.0)
            out["delta_" + key] = anchor + 0.35 * t
            out["uncertain_" + key] = np.where(
                abs(anchor) < 1.0, anchor + 0.35 * t, anchor
            )
    return out


def grade():
    writer = Record(ROOT)
    tests = []
    for main in ("valid", "cal"):
        for p, d in calibrate(main):
            g, st = boundaries(p)
            ok = usable(p)
            small = p == "weak"
            y = truth(p, "dog" if small else "broad")
            anchor = np.load(EDGE / ("oof_" + p + ".npy"))
            out = {}
            choices_here = choices(anchor, d)
            values = {}
            for k, z in choices_here.items():
                if not np.array_equal(np.isfinite(z), ok[g]):
                    raise ValueError("coverage")
                val = np.maximum.reduceat(z, st) if small else z
                use = ok if small else ok[g]
                m = report(y[use], val[use] >= 0)
                values[k] = val
                out[k] = dict(metrics=m)
                if small:
                    out[k]["fp_windows"] = int(((z >= 0) & (ok & ~y)[g]).sum())
                if not k.startswith(("delta_", "uncertain_", "add_")) or k in [
                    "delta_complete",
                    "add_complete",
                    "delta_scene",
                ]:
                    print(
                        p,
                        k,
                        m["tp"],
                        m["fp"],
                        m["fn"],
                        out[k].get("fp_windows", ""),
                        flush=True,
                    )
                if k != "anchor" and not k.startswith("uncertain_"):
                    a = "anchor" if k.startswith(("delta_", "add_")) else "independent"
                    if a != k:
                        tests.append((p, a, k))
            save(out, RES / (p + "74.json"))
            for k, z in values.items():
                writer.put(p, k, z, [p + "74", k, "metrics"])
    writer.finish()
    run(ROOT, tests, "intervals74")


if __name__ == "__main__":
    grade()
