"""Context-dependent expert weights on independently trained audio classifiers.

Each coefficient is affine in bounded audio cues. Only centered expert differences
interact with cues. Agreement therefore suppresses the entire adaptive term.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aggregate14 import FILE, TIME, TIMES, prior
from agreement28 import reference, subsets
from cross14 import change
from factor12 import fit as basefit
from factor12 import scores
from factor12 import threshold as homecut
from factor13 import collect
from fit12 import load
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjacent, adjust, create, splits
from scipy.optimize import minimize
from scipy.special import expit
from switch18 import styles
from views27 import load as separated
from views27 import picked

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TIMING = TIME + TIMES["full"]


@dataclass
class Sources:
    p: str
    d: object
    add: np.ndarray
    sound: np.ndarray
    neighbours: np.ndarray
    high: np.ndarray
    probes: np.ndarray
    fileprobes: np.ndarray
    extra: np.ndarray


def read(p):
    voice = p == "valid"
    d = create(p)
    raw, g, st = separated(p)
    if not np.array_equal(g, d.g) or not np.array_equal(st, d.st):
        raise ValueError("alignment")
    raw = raw.astype("f")
    sep = picked(raw)
    dog = sep[:, 0]
    delta = sep[:, 1:9].max(1) - dog
    talk = raw[:, 0, 0]
    vocal = raw[:, 0, 1:13].max(1)
    alt = raw[:, 0, 76:81].max(1)
    pant = raw[:, 0, 74:76].max(1)
    bark = raw[:, 0, 70]
    sounds = np.column_stack(
        [
            np.sqrt(talk),
            np.sqrt(vocal),
            np.sqrt(dog),
            np.sqrt(bark),
            np.sqrt(pant),
            np.sqrt(alt),
            delta,
            np.sqrt(np.maximum.reduceat(talk, st)[g]),
        ]
    )
    m = d.base.mean(1)
    _, left, r, _ = adjacent(m, d)
    high = np.maximum.reduceat(m, st)[g]
    low = np.minimum.reduceat(m, st)[g]
    i = np.arange(len(g)) - st[g]
    edge = ((i == 0) | (i == d.length[g] - 1)).astype(float)
    place = np.column_stack(
        [
            edge,
            expit(np.maximum(left, r)),
            expit(np.minimum(left, r)),
            np.tanh((high - m) * 0.4),
            np.tanh((m - low) * 0.4),
            np.tanh((abs(left - r)) * 0.4),
            np.tanh(m * 0.5),
            np.tanh(d.family.std(1)),
        ]
    )
    prefix = "b29" if voice else "w29"
    sepname = "b27" if voice else "w27room"
    tag = "v29" if voice else "s29"

    def cols(names):
        return collect(p, names)

    probes = cols([prefix + "_lang" + str(k) for k in range(4)])
    fileprobes = cols([tag + "_lang" + str(k) for k in range(4)])
    addon = np.column_stack(
        [
            cols([sepname + "_" + k for k in ["raw", "stems", "addon"]]),
            cols(
                [
                    prefix + "_" + k
                    for k in ["base", "fusion", "condition", "speechweight", "speech"]
                ]
            ),
            probes.mean(1),
        ]
    )
    extra = load(p, "b18_chain")[:, None].clip(-7.0, 7.0) if voice else None
    return Sources(
        p, d, addon, sounds.astype("d"), place, talk >= 0.5, probes, fileprobes, extra
    )


def variants():
    # pool, regime, strength, extra file probes
    return {
        "anchor": ("core", "static", 0.0, False),
        "stack": ("bank", "static", 0.0, False),
        "speech": ("bank", "speech", 0.7, False),
        "acoustic": ("bank", "sound", 0.7, False),
        "position": ("bank", "position", 0.7, False),
        "mixed": ("bank", "both", 0.7, False),
        "mild": ("bank", "both", 0.25, False),
        "strong": ("bank", "both", 1.6, False),
        "core_sound": ("core", "sound", 0.7, False),
        "core_position": ("core", "position", 0.7, False),
        "core_mixed": ("core", "both", 0.7, False),
        "core_mild": ("core", "both", 0.25, False),
        "probes": ("probes", "static", 0.0, True),
        "probe_mix": ("probes", "both", 0.7, True),
        "probe_mild": ("probes", "both", 0.25, True),
        "full": ("bank", "both", 0.7, True),
    }


def grid(s, spec, bump):
    pool, regime, gain, _ = spec
    x = s.d.base
    if pool == "probes":
        x = np.column_stack([x, s.probes])
    if pool == "bank":
        x = np.column_stack([x, s.d.family, s.add])
    if bump:
        x = np.column_stack([x, s.extra])
    n = x.shape[1]
    center = (
        np.ones(n) / n
        if s.p == "valid"
        else prior(TIMING + ["additional"] * (n - len(TIMING)), "window")
    )
    if not gain:
        return np.ascontiguousarray(x), center
    h = {
        "speech": s.sound[:, :1],
        "sound": s.sound,
        "position": s.neighbours,
        "both": np.column_stack([s.sound, s.neighbours]),
    }[regime]
    # Center vertical differences at the window mean. Use fixed scalings,
    # so no observations or labels from a held-out recording enter fitting.
    dev = x - x.mean(1, keepdims=True)
    h = np.clip(h * 2.0 - 1.0, -1.0, 1.0)
    z = (dev[:, None, :] * h[:, :, None]).reshape(len(x), -1)
    return np.column_stack([x, z * (gain / np.sqrt(h.shape[1]))]), center


def local(x, y, center, voice):
    ridge = 0.006 if voice else 0.007
    n = len(center)
    if x.shape[1] == n:
        return basefit(x, y, np.ones(len(y)), center, ridge)
    start = np.r_[0.0, center, np.zeros(x.shape[1] - n)]
    lam = np.full_like(start, ridge)
    lam[0] *= 0.024

    def objective(q):
        z = scores(x, q)
        e = q - start
        cost = np.mean(np.logaddexp(0.0, z) - y * z) + lam @ (e**2)
        r = (expit(z) - y) / len(z)
        return cost, np.r_[r.sum(), x.T @ r] + 2 * e * lam

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0)]
        + [(0.0, 1.75)] * n
        + [(None, None)] * (len(start) - 1 - n),
        options={"ftol": 1.0e-10, "maxiter": 350},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def gating(s, aux, c, w, cy, wy, probes):
    voice = s.p == "valid"
    ac = s.d.a
    if probes:
        ac = np.column_stack([ac, s.fileprobes])
    if voice:
        result = basefit(
            ac[c], cy[c], np.ones(c.sum()), np.ones(ac.shape[1]) / ac.shape[1], 0.012
        )
        return scores(ac, result)[s.d.g], None
    aw = aux.d.a
    if probes:
        aw = np.column_stack([aw, aux.fileprobes])
    ix = np.r_[c, w]
    sw = np.r_[np.full(len(c), 1.15), np.ones(len(w))]
    init = prior(FILE + ["added"] * (ac.shape[1] - len(FILE)), "clip")
    beta = basefit(np.vstack([ac, aw])[ix], np.r_[cy, wy][ix], sw[ix], init, 0.005)
    return scores(ac, beta)[s.d.g], scores(aw, beta)[aux.d.g]


def experiment(p):
    voice = p == "valid"
    s = read(p)
    aux = None if voice else read("weak")
    keep, y, g, st, masks = subsets(p)
    cy = truth(p, "dog")
    wy = None if voice else truth("weak", "dog")
    div = splits(p)
    bank = {}
    for use in [False, True]:
        bank[use] = {}
        for i, (fc, fw) in enumerate(div):
            for f in range(5):
                tr = (fc != f) & (fc >= 0)
                w = None if voice else (fw != f) & (fw >= 0)
                gate, z = gating(s, aux, tr, w, cy, wy, use)
                bank[use][i, f] = (tr[g], (fc == f)[g], w, gate, z)
    ref = reference(p)
    table = {}
    arrays = {}
    for name, spec in variants().items():
        choices = []
        cuts = []
        influence = []
        for alt in range(1 + int(voice)):
            x, center = grid(s, spec, alt)
            if not voice:
                wx = grid(aux, spec, False)[0]
            result = np.full((len(div), len(y)), np.nan)
            for (i, _), (tr, held, w, gate, bonus) in bank[spec[-1]].items():
                select = tr & cy[g]
                params = local(x[select], y[select], center, voice)
                z = scores(x, params)
                main = scores(x[:, : len(center)], params[: len(center) + 1])
                influence.append(float(np.mean(abs(z[held] - main[held]))))
                a = adjust(z, gate, voice)
                if voice:
                    cut = threshold(a[tr], y[tr])[0]
                else:
                    t = adjust(scores(wx, params), bonus, False)
                    peak = np.maximum.reduceat(t, aux.d.st)
                    cut = homecut(a[tr], y[tr], peak[w], wy[w], t[(w & ~wy)[aux.d.g]])
                result[i, held] = a[held] - cut
                cuts.append(float(cut))
            if not np.array_equal(
                np.isfinite(result), np.broadcast_to(keep, result.shape)
            ):
                raise ValueError("fold coverage")
            choices.append(result.mean(0))
        q = styles(*choices, g, st)["confirmed"] if voice else choices[0]
        if name == "anchor" and not np.allclose(q, ref, atol=1.0e-6, equal_nan=True):
            raise ValueError(
                (
                    "anchor mismatch",
                    np.nanmax(abs(q - ref)),
                    np.count_nonzero((q >= 0) != (ref >= 0)),
                )
            )
        good = q >= 0
        score = report(y[keep], good[keep])
        bad = keep & (good != y)
        types = {k: int((bad & v).sum()) for k, v in masks.items()}
        if sum(types.values()) != score["fp"] + score["fn"]:
            raise ValueError("partition")
        h = s.high & keep
        high = report(y[h], good[h])
        table[name] = {
            "recipe": spec,
            "score": score,
            "errors": types,
            "high": high,
            "cuts": cuts,
            "mean_abs_shift": float(np.mean(influence)),
            "change": change(y[keep], ref[keep] >= 0, good[keep]),
        }
        arrays[name] = q
        print(
            p,
            name,
            *[score[k] for k in ["tp", "fp", "fn"]],
            *[round(score[k] * 100, 2) for k in ["precision", "recall", "f1"]],
            "high",
            high["fp"],
            high["fn"],
            round(np.mean(influence), 3),
            time.strftime("%T"),
            flush=True,
        )
    save(table, RES / (p + "_route30.json"))
    np.savez(MODELS / (p + "_route30.npz"), **arrays)


def record():
    from record16 import Record
    from uncertainty19 import run

    out = Record(ROOT)
    tasks = []
    for p in ["valid", "cal"]:
        name = p + "_route30"
        with np.load(MODELS / (name + ".npz")) as d:
            for k in d.files:
                out.put(p, k, d[k], [name, k, "score"])
        tasks.extend(
            (p, a, b)
            for a, b in [
                ("anchor", "core_mixed"),
                ("anchor", "stack"),
                ("stack", "acoustic"),
                ("stack", "position"),
                ("stack", "mixed"),
                ("probes", "probe_mix"),
                ("anchor", "probe_mild"),
                ("anchor", "mild"),
                ("anchor", "core_position"),
            ]
        )
    out.finish()
    run(ROOT, tasks, "intervals30")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["valid", "cal", "record"])
    MODELS.mkdir(exist_ok=True)
    for part in parser.parse_args().parts:
        if part == "record":
            record()
        else:
            experiment(part)
