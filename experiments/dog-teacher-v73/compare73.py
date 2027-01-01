"""Make boundary proposals with predicted neighbours only. Compare to V68 on identical folds."""

import numpy as np
from clean14 import usable
from edges73 import RES, ROOT, STORE
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from model68 import Inputs, calibrate
from rank28 import splits
from record16 import Record
from uncertainty19 import run


def baseline(p):
    if p not in ("valid", "cal"):
        raise ValueError(p)
    voice = p == "valid"
    branch = "voice" if voice else "home"
    d = Inputs(p, branch)
    weak = None if voice else Inputs("weak", branch)
    wy = None if voice else truth("weak", "dog")
    y, cy = truth(p), truth(p, "dog")
    scores = []
    if not voice:
        zweak = np.full(len(weak.g), np.nan)
    for fc, fw in splits(p):
        z = np.full((len(d.z), len(d.g)), np.nan)
        for j in range(5):
            tr = (fc >= 0) & (fc != j)
            w = None if voice else ((fw >= 0) & (fw != j))
            rule = calibrate(d, cy, y, tr, weak, wy, w)
            where = (fc == j)[d.g]
            z[:, where] = d.evaluate(rule)[:, where]
            if not voice:
                held = (fw == j)[weak.g]
                zweak[held] = weak.evaluate(rule)[0, held]
        scores.append(z)
    result = d.combine(np.mean(scores, 0))
    ok = usable(p)[d.g]
    if not np.array_equal(np.isfinite(result), ok):
        raise ValueError("holdout")
    r = report(y[ok], result[ok] >= 0)
    actual = tuple(r[k] for k in ("tp", "fp", "fn"))
    expected = (860, 52, 48) if voice else (740, 109, 111)
    if actual != expected:
        raise ValueError((p, actual))
    out = {p: result}
    if not voice:
        if not np.array_equal(np.isfinite(zweak), usable("weak")[weak.g]):
            raise ValueError("weak coverage")
        out["weak"] = zweak
    for k, a in out.items():
        np.save(STORE / ("oof_" + k + ".npy"), a)
    return out


def edges(z, g):
    have_l = np.r_[False, g[1:] == g[:-1]]
    have_r = np.r_[g[1:] == g[:-1], False]
    left = np.where(have_l, np.roll(z, 1), -99.0)
    right = np.where(have_r, np.roll(z, -1), -99.0)
    active = ((left >= 0) ^ (right >= 0)) & np.isfinite(z)
    return (
        active,
        have_l & have_r,
        (left >= 0).astype(int),
        np.minimum(abs(left), abs(right)),
    )


def variants(z, g, d, all_tasks):
    active, middle, side, support = edges(z, g)
    idx = np.arange(len(g))
    out = {"anchor": z}
    choices = {k: d[k][idx, side] for k in d}
    choices["joint"] = all_tasks[idx, side]
    choices["average"] = np.mean(
        [choices[t] for t in ("on_grid", "dense", "joint")], axis=0
    )
    for k, u in choices.items():
        for name, b, mask in [
            ("blend", 0.5, active),
            ("internal", 0.5, active & middle),
            ("outer", 0.5, active & ~middle),
            ("cautious", 0.35, active & (support > 0.75)),
            ("equal", 1.0, active),
            ("replace", None, active),
        ]:
            out[k + "_" + name] = np.where(mask, z + b * u if b else u, z)
    for s in out.values():
        if (np.isfinite(z) != np.isfinite(s)).any() or not np.allclose(
            s[~active], z[~active], equal_nan=True
        ):
            raise ValueError("changed other decisions")
    return out


def summarize(base):
    compare = []
    writer = Record(ROOT)
    for p, z in base.items():
        g, st = boundaries(p)
        ok = usable(p)
        weak = p == "weak"
        y = truth(p, "dog" if weak else "broad")
        key = "b73" if p == "valid" else "w73"
        with np.load(STORE / (key + "_" + p + ".npz")) as f:
            d = {k: f[k] for k in f.files}
        with np.load(STORE / ("joint73_" + p + ".npz")) as f:
            joint = f["dense"]
        models = variants(z, g, d, joint)
        data = {}
        decisions = {}
        for k, x in models.items():
            vec = np.maximum.reduceat(x, st) if weak else x
            decisions[k] = vec
            use = ok if weak else ok[g]
            m = report(y[use], vec[use] >= 0)
            extra = {}
            if weak:
                extra["fp_windows"] = int(((x >= 0) & (ok & ~y)[g]).sum())
            else:
                extra["repaired"] = int((((x >= 0) == y) & ((z >= 0) != y) & use).sum())
                extra["damaged"] = int((((x >= 0) != y) & ((z >= 0) == y) & use).sum())
            data[k] = {"metrics": m, **extra}
            if k in (
                "anchor",
                "dense_blend",
                "average_internal",
                "average_blend",
                "dense_replace",
                "average_cautious",
            ):
                print(p, k, m["tp"], m["fp"], m["fn"], extra, flush=True)
            if k in (
                "dense_blend",
                "average_internal",
                "average_blend",
                "average_cautious",
                "dense_replace",
                "joint_blend",
                "signal_blend",
                "views_blend",
                "on_grid_blend",
                "dense_equal",
                "views_replace",
                "signal_cautious",
            ):
                compare.append((p, "anchor", k))
        active, inside, _, _ = edges(z, g)
        info = {}
        if not weak:
            for k, part in [
                ("internal", inside),
                ("outer", ~inside),
                ("all", np.ones(len(g), bool)),
            ]:
                pick = active & part
                info[k] = dict(
                    eligible=int(pick.sum()), confusion=report(y[pick], z[pick] >= 0)
                )
        save(dict(eligibility=info, results=data), RES / (p + "73.json"))
        for k, x in decisions.items():
            writer.put(p, k, x, [p + "73", "results", k, "metrics"])
    writer.finish()
    run(ROOT, compare, "intervals73")


if __name__ == "__main__":
    summarize({**baseline("valid"), **baseline("cal")})
