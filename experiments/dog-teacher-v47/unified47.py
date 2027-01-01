"""Can an input without a profile switch serve both label conventions?

Each base score comes from a training-only detector. Fit confidence weights on
the other folds. No path, duration, dataset identity, or channel is a feature.
"""

import argparse
from dataclasses import dataclass

import numpy as np
from agreement28 import reference
from clean14 import usable
from factor12 import fit
from factor12 import scores as linear
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from rank28 import splits
from record16 import Record
from transfer47 import PAIRS, RES, ROOT, scores
from uncertainty19 import run

PARTS = ("cal", "valid", "weak")
RANGE = np.arange(-100, 101) * 0.05
KINDS = (
    "bark",
    "home",
    "mean",
    "pooled",
    "room_prior",
    "agreement",
    "context",
    "conditional",
)


@dataclass
class Data:
    raw: np.ndarray
    matrix: np.ndarray
    audio: np.ndarray
    g: np.ndarray
    st: np.ndarray
    gate: np.ndarray
    y: np.ndarray
    ok: np.ndarray


def observations(p):
    g, st = boundaries(p)
    raw = np.stack([scores(p, k) for k in PAIRS], 1).astype("d").clip(-7, 7)
    x = raw.reshape(len(raw), -1)
    mean = raw.mean(1)
    peak = np.maximum.reduceat(mean, st)[g]
    lo = np.minimum.reduceat(mean, st)[g]
    u = np.column_stack(
        [mean.min(1), mean.max(1), raw.min(1), raw.max(1), np.median(raw, 1)]
    )
    extreme = np.maximum.reduceat(u, st)[g]
    return raw, x, np.column_stack([x, u, peak, lo, extreme]), g, st


def load(p):
    if p not in PARTS:
        raise ValueError(p)
    raw, x, z, g, st = observations(p)
    gate = truth(p, "dog")
    y = np.zeros(len(g), bool) if p == "weak" else truth(p)
    return Data(raw, x, z, g, st, gate, y, usable(p))


def design(d, mode):
    if mode == "agreement":
        return d.audio[:, :-12]
    if mode == "context":
        return d.audio
    return d.matrix


def prior(mode, n):
    w = np.array([0.25, 0.75] if mode == "room_prior" else [0.5, 0.5])
    return np.r_[np.tile(w, len(PAIRS)) / len(PAIRS), np.zeros(n - 2 * len(PAIRS))]


def measures(y, z):
    p = z[y]
    q = z[~y]
    tp = len(p) - np.searchsorted(np.sort(p), RANGE)
    fp = len(q) - np.searchsorted(np.sort(q), RANGE)
    precision = tp / np.maximum(1, tp + fp)
    recall = tp / max(1, len(p))
    return np.minimum(precision, recall), 2 * tp / np.maximum(1, len(p) + tp + fp)


def threshold(data, train, zz, which):
    a = []
    for k in which:
        d = data[k]
        ii = train[k][d.g]
        u, v = measures(d.y[ii], zz[k][ii])
        a.append(0.74 * u + 0.26 * v)
    a = np.stack(a)
    objective = 0.67 * a.min(0) + 0.33 * a.mean(0)
    if "cal" in which:
        d = data["weak"]
        xx = train["weak"]
        z = zz["weak"]
        _, v = measures(d.gate[xx], np.maximum.reduceat(z, d.st)[xx])
        absent = z[(xx & ~d.gate)[d.g]]
        fp = len(absent) - np.searchsorted(np.sort(absent), RANGE)
        objective += 0.075 * v - 0.000095 * fp
    return float(RANGE[np.argmax(np.convolve(objective, np.ones(7) / 7, "valid")) + 3])


def train_one(data, train, mode, scope):
    d0 = data["cal"]
    if mode in ("bark", "home", "mean"):
        coef = prior("mean", d0.matrix.shape[1])
        if mode != "mean":
            coef[1 if mode == "bark" else 0 :: 2] = 0
            coef *= 2
        return np.r_[0.0, coef]
    x, y, w = [], [], []
    for k in scope:
        d = data[k]
        rows = train[k][d.g]
        if mode == "conditional":
            weight = np.where(d.gate[d.g], 1.0, 0.08)
        else:
            weight = np.ones(len(rows))
        x.append(design(d, mode)[rows])
        y.append(d.y[rows])
        w.append(weight[rows] / max(1, int(d.y[rows].sum())))
    if "cal" in scope:
        d = data["weak"]
        rows = (train["weak"] & ~d.gate)[d.g]
        x.append(design(d, mode)[rows])
        y.append(d.y[rows])
        w.append(np.full(rows.sum(), 0.14 / max(1, int(y[0].sum()))))
    return fit(
        np.concatenate(x),
        np.concatenate(y),
        np.concatenate(w),
        prior(mode, x[0].shape[1]),
        0.003,
    )


def folds(data):
    fc, fw = splits("cal")[0]
    for fv, _ in splits("valid"):
        z = {"cal": fc, "valid": fv, "weak": fw}
        for p, d in data.items():
            if not np.array_equal(z[p] >= 0, d.ok):
                raise ValueError("fold alignment")
        yield z


def run_one(data, mode, protocol, full=False):
    if protocol not in {"universal", "cuts", "profiles"}:
        raise ValueError(protocol)
    pool = ("cal", "valid")
    scopes = (pool,) if protocol == "universal" else (("cal",), ("valid",))
    avg = {p: [] for p in data}
    rules = []
    for group in list(folds(data)) if not full else [None]:
        out = {p: np.full(len(d.g), np.nan) for p, d in data.items()}
        for fold in range(5) if not full else [0]:
            train = {
                p: d.ok & (group[p] != fold) if not full else d.ok.copy()
                for p, d in data.items()
            }
            for scope in scopes:
                c = train_one(
                    data, train, mode, scope if protocol == "profiles" else pool
                )
                values = {p: linear(design(d, mode), c) for p, d in data.items()}
                cut = threshold(data, train, values, scope)
                if full:
                    rules.append(
                        {
                            "scope": list(scope),
                            "coefficients": c.tolist(),
                            "threshold": cut,
                        }
                    )
                for p in (*scope, *(["weak"] if "cal" in scope else [])):
                    d = data[p]
                    rows = (group[p] == fold)[d.g] if not full else d.ok[d.g]
                    if not full and (
                        np.isfinite(out[p][rows]).any() or train[p][d.g][rows].any()
                    ):
                        raise ValueError("repeated fold or in-sample")
                    out[p][rows] = values[p][rows] - cut
        for p, d in data.items():
            if not np.array_equal(np.isfinite(out[p]), d.ok[d.g]):
                raise ValueError("incomplete")
            avg[p].append(out[p])
    return {p: np.mean(zz, 0) for p, zz in avg.items()}, rules


def compute():
    data = {p: load(p) for p in PARTS}
    out = {}
    values = {}

    def add(tag, p, z):
        d = data[p]
        k = "weak" if p == "weak" else p
        y = d.gate if p == "weak" else d.y
        clip = np.maximum.reduceat(z, d.st)
        score = clip if p == "weak" else z
        ok = np.isfinite(score)
        a = report(y[ok], score[ok] >= 0)
        out.setdefault(tag, {})[k] = a
        out[tag][k + "_files"] = report(d.gate[d.ok], clip[d.ok] >= 0)
        if p == "weak":
            out[tag]["negative_windows"] = int(((z >= 0) & (d.ok & ~d.gate)[d.g]).sum())
        values[(tag, p)] = score

    for p in ("cal", "valid"):
        add("anchor", p, reference(p))
    for mode in KINDS:
        for protocol in ["universal", "cuts", "profiles"]:
            if mode in ("bark", "home", "mean") and protocol == "profiles":
                continue
            tag = mode + "_" + protocol
            zz, _ = run_one(data, mode, protocol)
            for p, z in zz.items():
                add(tag, p, z)
            print(
                tag,
                *[tuple(out[tag][p][k] for k in ("tp", "fp", "fn")) for p in PARTS],
                out[tag]["negative_windows"],
                flush=True,
            )
    save(out, RES / "scores47.json")
    rec = Record(ROOT)
    for (tag, p), z in values.items():
        rec.put(p, tag, z, ["scores47", tag, p])
    rec.finish()
    run(
        ROOT,
        [
            (p, "anchor", mode + "_" + protocol)
            for p in PARTS[:2]
            for mode in ("pooled", "context")
            for protocol in ("universal", "profiles")
        ],
        "intervals47",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", choices=KINDS)
    args = ap.parse_args()
    if args.freeze:
        _, rules = run_one({p: load(p) for p in PARTS}, args.freeze, "universal", True)
        save(
            {"mode": args.freeze, "features": PAIRS, "rule": rules[0]},
            RES / ("candidate47_" + args.freeze + ".json"),
        )
    else:
        compute()
