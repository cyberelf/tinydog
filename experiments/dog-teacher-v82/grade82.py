"""Only change the original V76 margins for recordings up to five seconds."""

import numpy as np
from blend76 import STORE
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from pad82 import RES, ROOT, VARIANTS
from probe82 import process, rows
from record16 import Record
from uncertainty19 import run


def corrections(p, z, read=process):
    idx, ln, u, g, loc = rows(p)
    if z.shape != u.shape:
        raise ValueError("positions")
    if not len(idx):
        return {}
    values = {k: read(p, k) for k in ["control", *VARIANTS]}
    values["padded"] = {
        k: np.mean([values[v][k] for v in ["short", "mirror", "loop"]], 0)
        for k in ["scene", "window"]
    }
    values["all"] = {
        k: np.mean([values[v][k] for v in ["control", *VARIANTS]], 0)
        for k in ["scene", "window"]
    }
    out = {}

    def update(key, delta):
        v = z.copy()
        v[u] += delta
        if not np.isfinite(v).all():
            raise ValueError("coverage")
        out[key] = v

    for key, d in values.items():
        scene = d["scene"].mean(1)[g].clip(-4, 4)
        window = d["window"].mean(1).clip(-4, 4)
        update(key + "_scene", 0.24 * scene)
        update(key + "_window", 0.24 * window)
        update(key + "_both", 0.20 * window + 0.14 * scene)
        if key != "control":
            gate = (scene - values["control"]["scene"].mean(1)[g].clip(-4, 4)).clip(
                -2, 2
            )
            delta = (window - values["control"]["window"].mean(1).clip(-4, 4)).clip(
                -2, 2
            )
            update(key + "_diff", 0.35 * delta + 0.15 * gate)
            update(key + "_source", 0.35 * gate)
    return out


def main():
    writer = Record(ROOT)
    trials = []
    p = "valid"
    with np.load(STORE / (p + ".npz")) as f:
        z = f["either"]
    out = {"v76": z, **corrections(p, z)}
    y = truth(p)
    ix, ln, u, i, loc = rows(p)
    g, st = boundaries(p)
    if len(ix) != 141 or u.sum() != 714:
        raise ValueError("sample")
    obj = {}
    for name, s in out.items():
        if not np.array_equal(s[~u], z[~u]):
            raise ValueError("long files")
        r = report(y, s >= 0)
        hits = np.maximum.reduceat(s, st) >= 0
        file = report(truth(p, "dog")[ix], hits[ix])
        sh = report(y[u], s[u] >= 0)
        obj[name] = dict(total=r, short=sh, short_presence=file)
        print(
            name,
            *[r[k] for k in ("tp", "fp", "fn")],
            file["fp"],
            file["fn"],
            flush=True,
        )
        if name in (
            "control_both",
            "short_both",
            "tight_both",
            "mirror_both",
            "loop_both",
            "padded_diff",
            "all_both",
        ):
            trials.append((p, "v76", name))
    save(obj, RES / "valid82.json")
    for name, s in out.items():
        writer.put(p, name, s, ["valid82", name, "total"])
    writer.finish()
    run(ROOT, trials, "intervals82")


if __name__ == "__main__":
    main()
