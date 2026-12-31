"""Map ordinal count probabilities back to windows without a reference at inference."""

import argparse

import numpy as np
from aggregate14 import FILE, prior
from agreement28 import reference
from cache11 import CACHE
from clean14 import usable
from count35 import KINDS, MODELS
from damage34 import coefficient, cues, design, folds
from damage34 import variants as gates
from factor12 import scores
from factor12 import threshold as homecut
from frontier35 import RES, ROOT
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust
from record16 import Record
from scipy.special import expit
from switch18 import styles
from uncertainty19 import run


def variants(p):
    out = {"anchor": ("anchor", None, "plain", 0.0)}
    for k in KINDS:
        out[k] = ("anchor", k, "linear", 1.0)
        out["blend_" + k] = ("anchor", k, "linear", 0.32)
    out["ensemble"] = ("anchor", "mean", "linear", 0.32)
    out["soft"] = ("anchor", "mean", "linear", 0.12)
    out["shift"] = ("anchor", "mean", "shift", 0.36)
    out["bias"] = ("anchor", "mean", "shift", 0.16)
    if p == "cal":
        out["duration"] = ("duration_cost", None, "plain", 0.0)
        out["duration_shift"] = ("duration_cost", "mean", "shift", 0.36)
        out["duration_ordinal"] = ("duration_cost", "mean", "linear", 0.32)
    return out


def counts(p):
    branch = "b35" if p == "valid" else "w35"
    d = {}
    for k in KINDS:
        prefix = "" if k == "direct" else "ordinal_"
        d[k] = np.load(CACHE / p / (prefix + branch + "_" + k + ".npy")).astype("d")
    d["mean"] = np.mean(
        [d[k] for k in KINDS if k not in ("direct", "positive")], axis=0
    )
    return d


def reorder(z, g):
    # Each recording owns a contiguous block of order-statistic predictions.
    ix = np.lexsort((np.arange(len(g)), -z, g))
    rank = np.empty_like(ix)
    rank[ix] = np.arange(len(ix))
    if not np.array_equal(g[rank], g):
        raise ValueError("recording boundary")
    return rank


def align(z, d):
    g, st = d.g, d.st
    n = len(st)

    def shift(mean):
        if len(mean) != len(z):
            raise ValueError("wrong count grid")
        k = np.add.reduceat(expit(mean), st)
        lo = np.full(n, -12.0)
        hi = np.full(n, 12.0)
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            high = np.add.reduceat(expit(z + mid[g]), st) > k
            hi = np.where(high, mid, hi)
            lo = np.where(high, lo, mid)
        return (0.5 * (lo + hi))[g].clip(-3.0, 3.0)

    return shift


def alternatives(z, d, c):
    rank = reorder(z, d.g)
    q = {k: (u if k == "direct" else u[rank]) for k, u in c.items()}
    q["shift"] = z + align(z, d)(c["mean"])
    return q


def signal(z, alt, spec):
    _, key, kind, ratio = spec
    if key is None:
        return z
    q = alt["shift" if kind == "shift" else key]
    return (1.0 - ratio) * z + ratio * q


def scene(p, kind, cy, wy, tr, w, risk, d, aux):
    opt = gates()[kind]
    x = design(d, opt[1])
    if p == "valid":
        init = np.ones(x.shape[1]) / x.shape[1]
        a = coefficient(x[tr], cy[tr], np.ones(tr.sum()), risk[tr], opt, init, 0.012)
        return scores(x, a)[d.g], None
    r = design(aux, opt[1])
    use = np.r_[tr, w]
    weights = np.r_[np.full(len(tr), 1.15), np.ones(len(w))]
    a = coefficient(
        np.vstack([x[tr], r[w]]),
        np.r_[cy[tr], wy[w]],
        weights[use],
        risk[use],
        opt,
        prior(FILE, "clip"),
        0.005,
    )
    return scores(x, a)[d.g], scores(r, a)[aux.g]


def evaluate(p):
    voice = p == "valid"
    d = cues(p)
    aux = None if voice else cues("weak")
    cy = truth(p, "dog")
    wy = None if voice else truth("weak", "dog")
    y = truth(p)
    g = d.g
    good = usable(p)[g]
    ref = reference(p)
    inputs = counts(p)
    if not voice:
        weak = counts("weak")
    cases = variants(p)
    shape = (3 if voice else 1, len(y))
    primary = {k: np.full(shape, np.nan) for k in cases}
    second = {k: np.full(shape if voice else (len(aux.g),), np.nan) for k in cases}
    cuts = {k: [] for k in cases}
    for i, _, tr, held, w, wh, risk, a, b in folds(p, d, aux):
        gates1 = {v[0]: None for v in cases.values()}
        for gate in gates1:
            gates1[gate] = scene(p, gate, cy, wy, tr, w, risk, d, aux)
        first = alternatives(a, d, inputs)
        other = alternatives(b, d if voice else aux, inputs if voice else weak)
        for name, spec in cases.items():
            u, t = gates1[spec[0]]
            q = adjust(signal(a, first, spec), u, voice)
            r = adjust(signal(b, other, spec), u if voice else t, voice)
            if voice:
                cut = threshold(q[tr[g]], y[tr[g]])[0]
                cut2 = threshold(r[tr[g]], y[tr[g]])[0]
                second[name][i, held[g]] = r[held[g]] - cut2
            else:
                peak = np.maximum.reduceat(r, aux.st)
                cut = homecut(q[tr[g]], y[tr[g]], peak[w], wy[w], r[(w & ~wy)[aux.g]])
                second[name][wh[aux.g]] = r[wh[aux.g]] - cut
            primary[name][i, held[g]] = q[held[g]] - cut
            cuts[name].append(float(cut))
    table = {}
    predictions = {}
    for name, spec in cases.items():
        z = primary[name].mean(0)
        if voice:
            z = styles(z, second[name].mean(0), g, d.st)["confirmed"]
        if not np.array_equal(np.isfinite(z), good):
            raise ValueError("window mask")
        if name == "anchor" and not np.allclose(z, ref, equal_nan=True, atol=0.000001):
            raise ValueError("reference")
        predictions[name] = z
        h = z >= 0
        result = report(y[good], h[good])
        delta = np.add.reduceat(h, d.st) - np.add.reduceat(y, d.st)
        ok = cy & usable(p)
        row = {
            "total": result,
            "spec": spec,
            "thresholds": cuts[name],
            "positive_exact_count": int((delta[ok] == 0).sum()),
            "positive_mae": float(np.abs(delta[ok]).mean()),
            "empty_fp": int((h & ~cy[g] & good).sum()),
        }
        if not voice:
            t = second[name]
            wp = np.maximum.reduceat(t, aux.st)
            mask = usable("weak")
            if not np.array_equal(np.isfinite(wp), mask):
                raise ValueError("clip mask")
            predictions["weak_" + name] = wp
            row["weak"] = report(wy[mask], wp[mask] >= 0)
            row["negative_windows"] = int(((t >= 0) & (mask & ~wy)[aux.g]).sum())
        table[name] = row
        print(
            p,
            name,
            *[result[k] for k in ["tp", "fp", "fn"]],
            *[round(result[k] * 100, 2) for k in ["precision", "recall"]],
            "exact",
            row["positive_exact_count"],
            round(row["positive_mae"], 2),
            "empty",
            row["empty_fp"],
            "weak",
            row.get("negative_windows"),
            flush=True,
        )
    save(table, RES / (p + "_count35.json"))
    np.savez(MODELS / (p + "_count35.npz"), **predictions)


def record():
    out = Record(ROOT)
    pairs = []
    for p in ["valid", "cal"]:
        key = p + "_count35"
        with np.load(MODELS / (key + ".npz")) as data:
            for name in variants(p):
                out.put(p, name, data[name], [key, name, "total"])
                if p == "cal":
                    out.put("weak", name, data["weak_" + name], [key, name, "weak"])
        for a, b in [
            ("anchor", "ensemble"),
            ("anchor", "shift"),
            ("direct", "joint"),
            ("anchor", "blend_joint"),
        ]:
            pairs.append((p, a, b))
            if p == "cal":
                pairs.append(("weak", a, b))
    out.finish()
    run(ROOT, pairs, "intervals35")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal", "record"])
    for p in ap.parse_args().parts:
        if p == "record":
            record()
        else:
            evaluate(p)
