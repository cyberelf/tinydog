"""Score quantile fits alone, and as changes to a previously computed waveform decision."""

import numpy as np
from blend76 import STORE as PREV
from blend76 import frontier
from clean14 import usable
from fit12 import boundaries
from grade74 import calibrate
from learn13 import truth
from learning import report, save
from record16 import Record
from uncertainty19 import run

from tails77 import RES, ROOT, STORE


def load(p):
    with np.load(STORE / (p + ".npz")) as f:
        return {k: f[k] for k in f.files}


def changes(a, raw):
    out = {"anchor": a, **raw}
    for k, x in raw.items():
        if k.endswith("_control"):
            continue
        v = raw[k.split("_")[0] + "_control"]
        # Influence is bounded to prevent outliers from deciding entire recordings.
        out["adjust_" + k] = a + 0.5 * (x - v).clip(-1.4, 1.4)
    return out


def grade():
    table = Record(ROOT)
    tests = []
    diag = {}
    for main in ("valid", "cal"):
        for p, d in calibrate(main, load):
            small = p == "weak"
            g, st = boundaries(p)
            ok = usable(p)
            use = ok if small else ok[g]
            y = truth(p, "dog" if small else "broad")
            with np.load(PREV / (p + ".npz")) as ref:
                a = ref["either" if p == "valid" else "anchor"]
            scores = changes(a, d)
            summary = {}
            val = {}
            for k, x in scores.items():
                if not np.array_equal(np.isfinite(x), ok[g]):
                    raise ValueError("coverage")
                v = np.maximum.reduceat(x, st) if small else x
                val[k] = v
                r = report(y[use], v[use] >= 0)
                summary[k] = dict(metrics=r)
                if small:
                    summary[k]["fp_windows"] = int(((x >= 0) & (ok & ~y)[g]).sum())
                else:
                    diag.setdefault(p, {})[k] = frontier(y[use], x[use])
                if k.endswith(("_focus", "_control", "_bag")) or k == "anchor":
                    print(
                        p,
                        k,
                        r["tp"],
                        r["fp"],
                        r["fn"],
                        summary[k].get("fp_windows", ""),
                        flush=True,
                    )
                if k.endswith(("_focus", "_high", "_bag", "_rare", "_light")):
                    source = (
                        "anchor"
                        if k.startswith("adjust_")
                        else k.split("_")[0] + "_control"
                    )
                    tests.append((p, source, k))
            save(summary, RES / (p + "77.json"))
            for k, v in val.items():
                table.put(p, k, v, [p + "77", k, "metrics"])
    save(diag, RES / "frontier77.json")
    table.finish()
    run(ROOT, tests, "intervals77")


if __name__ == "__main__":
    grade()
