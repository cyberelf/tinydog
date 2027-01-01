"""Use mismatches between matched training policies as acoustic evidence.

Ask separately whether a disagreement predicts a recording-level error or
an incorrect time within a recording. Fit model deltas inside each outer fold.
"""

import argparse
from pathlib import Path

import numpy as np
from agreement28 import reference
from check35 import scene
from clean14 import usable
from damage34 import cues, folds
from factor12 import threshold as homecut
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust
from record16 import Record
from residual41 import correction
from scipy.special import expit
from switch18 import styles
from uncertainty19 import run
from unified47 import observations

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def inputs(p):
    raw, x, _, g, st = observations(p)
    gap = raw[:, :, 0] - raw[:, :, 1]
    avg = raw.mean(1)
    prev = np.maximum(np.arange(len(g)) - 1, st[g])
    last = np.r_[st[1:], len(g)] - 1
    after = np.minimum(np.arange(len(g)) + 1, last[g])

    def mean(a):
        return np.add.reduceat(a, st) / np.bincount(g)[:, None]

    rate = expit(avg)
    strength = np.abs(gap)
    core = np.column_stack(
        [
            avg,
            raw.std(1),
            gap.mean(1),
            strength.mean(1),
            gap.std(1),
            np.maximum.reduceat(avg, st)[g] - avg,
            mean(rate)[g],
            rate[:, 0] * rate[:, 1],
        ]
    )
    adj = np.column_stack([core, core[prev] - core, core[after] - core])
    # Fixed random Fourier basis, with no observations used to set the length scale.
    rng = np.random.default_rng(4907)
    u = np.tanh(np.column_stack([x, adj]) / 3.0)
    proj = rng.standard_normal((u.shape[1], 64)) / np.sqrt(u.shape[1])
    fourier = np.sqrt(2) * np.cos(2.5 * u @ proj + rng.uniform(0, np.pi * 2, 64))
    return (
        {
            "gap": gap,
            "raw": x,
            "core": core,
            "near": adj,
            "kernel": np.column_stack([core, fourier]),
        },
        g,
        st,
    )


def record_map(h, st, g):
    avg = np.add.reduceat(h, st) / np.bincount(g)[:, None]
    pk = np.maximum.reduceat(h, st)
    return np.column_stack([avg, pk, np.minimum.reduceat(h, st)])


def specs():
    out = {"anchor": ("gap", 0.0, 0.0)}
    for a in ["gap", "raw", "core", "near", "kernel"]:
        out[a + "_clip"] = (a, 0.0, 1.0)
        out[a + "_time"] = (a, 1.0, 0.0)
        out[a + "_both"] = (a, 1.0, 1.0)
        out[a + "_soft"] = (a, 0.4, 0.4)
    return out


def prep(p):
    home = p == "cal"
    d = cues(p)
    aux = cues("weak") if home else None
    a, g, st = inputs(p)
    if not np.array_equal(g, d.g):
        raise ValueError("alignment")
    x = {k: record_map(v, st, g) for k, v in a.items()}
    if home:
        b, h, ss = inputs("weak")
        if not np.array_equal(h, aux.g):
            raise ValueError("weak alignment")
        for k, v in b.items():
            x[k] = np.vstack([x[k], record_map(v, ss, h)])
            a[k] = np.vstack([a[k], v])
    return d, aux, a, x


def corrections(z, base, features, mask, target, regularization):
    return correction(
        z, base, features, mask, target, ("direct", regularization, 1.0, True)
    )[0]


def evaluate(p, prepared=None, custom=None, selected=None):
    d, aux, x, r = prep(p) if prepared is None else prepared
    home = p == "cal"
    g, st = d.g, d.st
    y, cy = truth(p), truth(p, "dog")
    wy = truth("weak", "dog") if home else None
    n = 1 if custom is not None or home else 3
    opts = specs()
    if selected is not None:
        opts = {k: opts[k] for k in selected}
    pred = {k: np.full((n, len(y)), np.nan) for k in opts}
    second = {k: np.full((n, len(aux.g) if home else len(y)), np.nan) for k in opts}
    for i, j, tr, held, w, wh, risk, a, b in folds(p, d, aux, custom):
        ca, cb = scene(p, "anchor", cy, wy, tr, w, risk, d, aux)
        use = (tr & cy)[g]
        if home:
            clip = np.r_[ca[st], cb[aux.st]]
            base = np.vstack([d.base, aux.base])
            sample = np.r_[tr, w]
            whole = np.r_[cy, wy]
            current = np.r_[a, b]
            rows = np.r_[use, np.zeros(len(b), bool)]
            targets = np.r_[y, np.zeros(len(b), bool)]
        else:
            clip, base, sample, whole = ca[st], d.base, tr, cy
            current, rows, targets = a, use, y
        for view in {z[0] for z in opts.values()}:
            lam = 0.08 if view in ("kernel", "near") else 0.035
            dc = corrections(clip, base, r[view], sample, whole, 2 * lam)
            du = corrections(
                current,
                d.time if not home else np.vstack([d.time, aux.time]),
                x[view],
                rows,
                targets,
                lam,
            )
            if not home:
                db = corrections(b, d.time, x[view], use, y, lam)
            for k, (u, tw, cw) in opts.items():
                if u != view:
                    continue
                v = adjust(a + tw * du[: len(a)], ca + cw * dc[: len(cy)][g], not home)
                if home:
                    h = aux.g
                    z = adjust(b + tw * du[len(a) :], cb + cw * dc[len(cy) :][h], False)
                    cut = homecut(
                        v[tr[g]],
                        y[tr[g]],
                        np.maximum.reduceat(z, aux.st)[w],
                        wy[w],
                        z[(w & ~wy)[h]],
                    )
                    pred[k][i, held[g]] = v[held[g]] - cut
                    second[k][i, wh[h]] = z[wh[h]] - cut
                else:
                    z = adjust(b + tw * db, ca + cw * dc[g], True)
                    for table, val in [(pred, v), (second, z)]:
                        cut = threshold(val[tr[g]], y[tr[g]])[0]
                        table[k][i, held[g]] = val[held[g]] - cut
    result = {}
    values = {}
    ref = reference(p) if custom is None else None
    keep = usable(p)[g]
    for k in opts:
        z = pred[k].mean(0)
        other = second[k].mean(0)
        if not home:
            z = styles(z, other, g, st)["confirmed"]
        if not np.array_equal(np.isfinite(z), keep):
            raise ValueError(k)
        if (
            k == "anchor"
            and ref is not None
            and not np.allclose(z, ref, atol=1e-6, equal_nan=True)
        ):
            raise ValueError("anchor")
        values[k] = z
        row = {"total": report(y[keep], z[keep] >= 0)}
        if home:
            ok = usable("weak")
            val = np.maximum.reduceat(other, aux.st)
            if not np.array_equal(np.isfinite(val), ok):
                raise ValueError("weak")
            row["weak"] = report(wy[ok], val[ok] >= 0)
            row["negative_windows"] = int(((other >= 0) & (ok & ~wy)[aux.g]).sum())
            values["weak_" + k] = val
        result[k] = row
        if custom is None:
            print(
                p,
                k,
                *[row["total"][q] for q in ["tp", "fp", "fn"]],
                row.get("weak", {}).get("fp"),
                row.get("negative_windows"),
                flush=True,
            )
    return result, values


def compute():
    rec = Record(ROOT)
    todo = []
    for p in ["valid", "cal"]:
        info, values = evaluate(p)
        name = p + "_disagreement49"
        save(info, RES / (name + ".json"))
        for k in info:
            rec.put(p, k, values[k], [name, k, "total"])
            if p == "cal":
                rec.put("weak", k, values["weak_" + k], [name, k, "weak"])
        for k in (
            "gap_clip",
            "gap_both",
            "raw_both",
            "core_both",
            "near_both",
            "kernel_both",
            "kernel_soft",
        ):
            todo.append((p, "anchor", k))
    rec.finish()
    run(ROOT, todo, "intervals49")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.parse_args()
    compute()
