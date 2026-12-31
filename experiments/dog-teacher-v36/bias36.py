"""Predict recording-wide over- or under-detection from training residuals.

The requested correction is one scalar per recording. No time order or label from
an evaluation fold is used in estimating its correction or its decision threshold.
"""

import argparse
from pathlib import Path

import numpy as np
from agreement28 import reference
from check35 import scene
from clean14 import usable
from damage34 import cues, folds
from factor12 import threshold as homecut
from fit12 import load
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust
from record16 import Record
from scipy.special import expit
from switch18 import styles
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def variants(p):
    # features, loss, regularization, gain, presence model
    v = {"anchor": ("none", "shift", 1.0, 0.0, "anchor")}
    for k in ["volume", "audio", "contrast", "scene", "all"]:
        v[k] = (k, "shift", 3.0, 0.65, "anchor")
    for k in ["volume", "contrast", "all"]:
        v[k + "_count"] = (k, "count", 3.0, 0.65, "anchor")
        v[k + "_kernel"] = (k, "kernel", 1.5, 0.65, "anchor")
    v["gentle"] = ("all", "shift", 8.0, 0.35, "anchor")
    v["strong"] = ("all", "shift", 0.65, 0.85, "anchor")
    if p == "cal":
        v["duration"] = ("none", "shift", 1.0, 0.0, "duration_cost")
        v["duration_shift"] = ("all", "shift", 3.0, 0.65, "duration_cost")
        v["duration_contrast"] = ("contrast", "shift", 3.0, 0.65, "duration_cost")
    return v


def summarize(x, st, g):
    m = np.bincount(g)[:, None]
    mean = np.add.reduceat(x, st) / m
    var = np.maximum(0.0, np.add.reduceat(x * x, st) / m - mean**2)
    return np.column_stack(
        [mean, np.sqrt(var), np.maximum.reduceat(x, st), np.minimum.reduceat(x, st)]
    )


def tags(p, d):
    a, b = load(p, "atst").astype("d"), load(p, "passt").astype("d")
    yam = load(p, "yam").astype("d")
    z = 0.5 * (a + b)
    cues = np.column_stack(
        [
            z[:, :4].max(1),
            z[:, 4:7].max(1),
            z[:, 7],
            z[:, 10:12].max(1),
            z[:, 12],
            (a[:, :8].max(1) - b[:, :8].max(1)) ** 2,
            np.sqrt(yam[:, [0, 36, 40]]),
            np.sqrt(yam[:, 69:76].max(1)),
            np.sqrt(yam[:, 76:81].max(1)),
        ]
    )
    return summarize(cues, d.st, d.g)


def design(z, d, audio):
    g, st = d.g, d.st
    n = np.bincount(g)
    q = expit(z)

    def avg(v):
        return np.add.reduceat(v, st) / n

    size = summarize(z[:, None], st, g)
    mass = avg(q)
    volume = np.column_stack(
        [
            size,
            np.log(n),
            mass,
            avg(q * (1.0 - q)),
            avg(z > 0),
            avg(z > 1.7),
            avg(z < -1.7),
            avg(abs(z) < 0.65),
            mass - avg(z > 0),
            avg(abs(z - summarize(z[:, None], st, g)[g, 0])),
        ]
    )
    raw = d.time
    center = raw.mean(1)
    # Disagreements, rather than absolute clip confidence.
    frac = np.add.reduceat(expit(raw), st) / n[:, None]
    contrast = np.column_stack(
        [
            frac - mass[:, None],
            frac.std(1),
            avg(raw.std(1)),
            avg(raw.std(1) * q * (1.0 - q)),
            avg((z - center) * q),
            np.maximum.reduceat(raw, st) - size[:, 2:3],
        ]
    )
    evidence = np.column_stack([d.base, d.other])
    return {
        "volume": volume,
        "audio": audio,
        "scene": evidence,
        "contrast": contrast,
        "all": np.column_stack([volume, audio, evidence, contrast]),
    }


def targets(z, d, mask, y):
    g, _st = d.g, d.st
    n = np.bincount(g)[mask]
    t = mask[g]
    start = np.r_[0, n.cumsum()[:-1]]
    count = np.add.reduceat(y[t].astype("d"), start)
    values = z[t].clip(-8.0, 8.0)
    # Match the expected count, with 0.25 of a success and failure for stability.
    observed = n * (count + 0.25) / (n + 0.5)
    lo = np.full(len(n), -12.0)
    hi = np.full(len(n), 12.0)
    rows = np.repeat(np.arange(len(n)), n)
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        total = np.add.reduceat(expit(values + mid[rows]), start)
        high = total > observed
        hi = np.where(high, mid, hi)
        lo = np.where(high, lo, mid)
    shift = (0.5 * (lo + hi)).clip(-3.0, 3.0)
    q = expit(values)
    diff = count - np.add.reduceat(q, start)
    trust = np.add.reduceat(q * (1.0 - q), start)
    step = (diff / (trust + 0.45)).clip(-3.0, 3.0)
    return {"shift": shift, "count": step, "kernel": shift}


def kernel(u, v, rbf):
    m = (u @ v.T) / u.shape[1]
    if rbf:
        delta = (u**2).mean(1)[:, None] + (v**2).mean(1)[None, :] - 2 * m
        m = np.exp(-0.65 * delta.clip(0.0, 40.0)) + 0.25 * m
    return m


def bias(inputs, aux, mask, labels, spec):
    kind, rule, ridge, gain, _ = spec
    if not gain:
        return np.zeros(len(mask)), None
    x = inputs[kind]
    mu = x[mask].mean(0)
    sd = x[mask].std(0).clip(0.025, None)

    def scale(x):
        return ((x - mu) / sd).clip(-4.0, 4.0)

    train = scale(x[mask])
    y = labels[rule]
    k = kernel(train, train, rule == "kernel")
    beta = np.linalg.solve(k + ridge * np.eye(len(k)), y - y.mean())

    def score(v):
        return gain * (kernel(scale(v), train, rule == "kernel") @ beta).clip(-2.5, 2.5)

    return score(x), score(aux[kind]) if aux is not None else None


def evaluate(p, custom=None, prepared=None):
    voice = p == "valid"
    if prepared is None:
        d = cues(p)
        aux = None if voice else cues("weak")
    else:
        d, aux = prepared
    cy = truth(p, "dog")
    wy = None if voice else truth("weak", "dog")
    y = truth(p)
    g = d.g
    good = usable(p)[g]
    ref = reference(p) if custom is None else None
    cases = variants(p)
    audio = tags(p, d)
    alt_audio = None if voice else tags("weak", aux)
    shape = (3 if voice else 1, len(y))
    primary = {name: np.full(shape, np.nan) for name in cases}
    second = {
        name: np.full(shape if voice else (len(aux.g),), np.nan) for name in cases
    }
    impact = {k: [] for k in cases}
    for i, _, tr, held, w, wh, risk, a, b in folds(p, d, aux, custom):
        screens = {s[-1]: None for s in cases.values()}
        for k in screens:
            screens[k] = scene(p, k, cy, wy, tr, w, risk, d, aux)
        inputs = design(a, d, audio)
        other = None if voice else design(b, aux, alt_audio)
        mask = tr & cy
        requested = targets(a, d, mask, y)
        for name, spec in cases.items():
            u, t = screens[spec[-1]]
            shift, wa = bias(inputs, other, mask, requested, spec)
            dz = shift[g]
            impact[name].append(float(abs(shift[held]).mean()))
            q = adjust(a + dz, u, voice)
            if voice:
                r = adjust(b + dz, u, True)
                cut = threshold(q[tr[g]], y[tr[g]])[0]
                cut2 = threshold(r[tr[g]], y[tr[g]])[0]
                second[name][i, held[g]] = r[held[g]] - cut2
            else:
                r = adjust(b + (0.0 if wa is None else wa[aux.g]), t, False)
                peak = np.maximum.reduceat(r, aux.st)
                cut = homecut(q[tr[g]], y[tr[g]], peak[w], wy[w], r[(w & ~wy)[aux.g]])
                second[name][wh[aux.g]] = r[wh[aux.g]] - cut
            primary[name][i, held[g]] = q[held[g]] - cut
    table = {}
    predictions = {}
    for name, spec in cases.items():
        z = primary[name].mean(0)
        if voice:
            z = styles(z, second[name].mean(0), g, d.st)["confirmed"]
        if not np.array_equal(np.isfinite(z), good):
            raise ValueError("window mask")
        if (
            name == "anchor"
            and ref is not None
            and not np.allclose(z, ref, equal_nan=True, atol=0.000001)
        ):
            raise ValueError("reference")
        predictions[name] = z
        h = z >= 0
        result = report(y[good], h[good])
        delta = np.add.reduceat(h, d.st) - np.add.reduceat(y, d.st)
        ok = cy & usable(p)
        row = {
            "total": result,
            "spec": spec,
            "mean_shift": float(np.mean(impact[name])),
            "exact": int((delta[ok] == 0).sum()),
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
            row["exact"],
            round(row["positive_mae"], 2),
            "empty",
            row["empty_fp"],
            "weak",
            row.get("negative_windows"),
            flush=True,
        )
    if custom is not None:
        return table, predictions
    save(table, RES / (p + "_bias36.json"))
    np.savez(MODELS / (p + "_bias36.npz"), **predictions)


def record():
    out = Record(ROOT)
    pairs = []
    for p in ["valid", "cal"]:
        key = p + "_bias36"
        with np.load(MODELS / (key + ".npz")) as data:
            for name in variants(p):
                out.put(p, name, data[name], [key, name, "total"])
                if p == "cal":
                    out.put("weak", name, data["weak_" + name], [key, name, "weak"])
        for a, b in [
            ("anchor", "contrast_count"),
            *(
                [("anchor", "duration_contrast"), ("duration", "duration_contrast")]
                if p == "cal"
                else []
            ),
            ("anchor", "volume"),
            ("anchor", "all"),
            ("anchor", "all_count"),
            ("anchor", "all_kernel"),
        ]:
            pairs.append((p, a, b))
            if p == "cal":
                pairs.append(("weak", a, b))
    out.finish()
    run(ROOT, pairs, "intervals36")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["valid", "cal", "record"])
    for p in parser.parse_args().parts:
        if p == "record":
            record()
        else:
            evaluate(p)
