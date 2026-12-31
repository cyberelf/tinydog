"""Should one wrong recording with 15 alarms cost more than one with a single alarm?
Fit the recording filter using expected consequences of a local positive decision.
The timing model is fixed within a fold. Weak recordings never receive time labels.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aggregate14 import FILE, TIME, TIMES, prior
from agreement28 import reference
from clean14 import usable
from factor12 import fit, scores
from factor12 import threshold as homecut
from factor13 import collect
from fit12 import boundaries
from gated15 import PRESENCE, REFERENCE
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust, splits
from record16 import Record
from scipy.special import expit
from switch18 import styles
from uncertainty19 import run
from voicegate13 import matrix

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TIMING = TIME + TIMES["full"]
VSCENE = PRESENCE + ["v20_" + k for k in ["wav", "yam", "question", "shape"]]
MORE = {
    "valid": [
        "v15_sv_atst",
        "v15_sv_passt",
        "v15_sv_perch",
        "v16_a12",
        "v16_a23",
        "v16_a32",
        "v20_eff",
        "v20_biology",
        "v20_perch",
        "v22_dog0",
        "v22_dog1",
        "v22_dog2",
        "v29_lang0",
        "v29_lang1",
        "v29_lang2",
        "v29_lang3",
    ],
    "home": [
        "s14_home_dog",
        "s14_home_cat",
        "s14_weak_dog",
        "s14_weak_cat",
        "s14_duration",
        "sv14_house_dog",
        "sv14_house_cat",
        "sv14_domyam_dog",
        "sv14_domyam_cat",
        "sv14_domeat_dog",
        "sv14_domeat_cat",
        "sv14_domaves_dog",
        "sv14_domaves_cat",
        "s16_a12",
        "s16_a23",
    ],
}


@dataclass
class Data:
    base: np.ndarray
    other: np.ndarray
    time: np.ndarray
    summary: np.ndarray
    g: np.ndarray
    st: np.ndarray


def cues(p):
    g, st = boundaries(p)
    if p == "valid":
        base = matrix(p, VSCENE)
        other = matrix(p, MORE["valid"])
        local = matrix(p, REFERENCE + ["b18_chain"])
        experts = matrix(
            p,
            [
                "b14_tracks",
                "b19_review",
                "b24_light",
                "b25_direct",
                "b27_full",
                "b29_condition",
            ],
        )
    else:
        base = collect(p, FILE)
        other = collect(p, MORE["home"])
        local = collect(p, TIMING)
        experts = collect(
            p,
            [
                "w19_review",
                "w24_light",
                "w25more_direct",
                "w26_cat_negative",
                "w27room_full",
                "w29_condition",
            ],
        )
    bank = np.column_stack([local, experts])
    n = np.bincount(g).astype("d")
    high = np.maximum.reduceat(bank, st)
    freq = np.add.reduceat(expit(bank), st) / n[:, None]
    mass = np.log1p(np.add.reduceat(expit(bank), st))
    summary = np.column_stack([high, np.log(freq / (1.0 - freq)), 1.7 * mass - 2.0])
    if not np.isfinite(summary).all():
        raise ValueError("nonfinite recording evidence")
    return Data(base, other, local, summary, g, st)


def variants():
    # expected damage power, extra score bank, asymmetric cost
    return {
        "anchor": (0.0, "off", False),
        "square_root": (0.5, "off", False),
        "linear": (1.0, "off", False),
        "false_alarm": (1.0, "off", True),
        "presence": (0.0, "presence", False),
        "presence_cost": (0.5, "presence", False),
        "duration": (0.0, "duration", False),
        "duration_cost": (0.5, "duration", False),
        "both": (0.0, "both", False),
        "both_cost": (0.5, "both", False),
        "both_false": (1.0, "both", True),
    }


def design(data, view):
    x = [data.base]
    if view in ["presence", "both"]:
        x.append(data.other)
    if view in ["duration", "both"]:
        x.append(data.summary)
    return np.column_stack(x)


def consequences(z, st, cy, y=None):
    strength = expit(z)
    loss = np.add.reduceat(strength, st)
    if y is not None:
        # Only consulted on supervised training recordings.
        loss = np.where(cy, np.add.reduceat(strength * y, st), loss)
    return 1.0 + loss


def coefficient(x, clip, weight, damage, recipe, start, penalty):
    power, _, negative = recipe
    w = weight * damage**power
    if negative:
        w = np.where(
            ~clip, w, weight * np.average((damage**power)[~clip], weights=weight[~clip])
        )
    init = np.zeros(x.shape[1])
    init[: len(start)] = start
    return fit(x, clip, w, init, penalty)


def local(d, tr, voice, bump, y):
    x = d.time if not voice or bump else d.time[:, :-1]
    start = np.ones(x.shape[1]) / x.shape[1] if voice else prior(TIMING, "window")
    q = fit(x[tr], y[tr], np.ones(int(tr.sum())), start, 0.006 if voice else 0.007)
    return scores(x, q), q


def folds(p, d, aux, custom=None):
    voice = p == "valid"
    cy = truth(p, "dog")
    y = truth(p)
    if not voice:
        wy = truth("weak", "dog")
    g = d.g
    for i, (fc, fw) in enumerate(splits(p) if custom is None else [custom]):
        for j in range(5):
            tr = (fc >= 0) & (fc != j)
            m = tr[g] & cy[g]
            primary, coef = local(d, m, voice, False, y)
            risk = consequences(primary, d.st, cy & tr, y & tr[g])
            if voice:
                alt, _ = local(d, m, voice, True, y)
                yield i, j, tr, fc == j, None, None, risk, primary, alt
            else:
                wt = (fw >= 0) & (fw != j)
                z = scores(aux.time, coef)
                risk = np.r_[risk, consequences(z, aux.st, wy)]
                yield i, j, tr, fc == j, wt, fw == j, risk, primary, z


def evaluate(p, custom=None, prepared=None):
    voice = p == "valid"
    if prepared is not None:
        if voice or custom is None:
            raise ValueError("repeat only on household folds")
        d, aux = prepared
    else:
        d = cues(p)
        aux = None if voice else cues("weak")
    cy = truth(p, "dog")
    y = truth(p)
    if not voice:
        wy = truth("weak", "dog")
    g = d.g
    k = usable(p)[g]
    ref = reference(p) if custom is None else None
    table = {}
    predictions = {}
    items = list(folds(p, d, aux, custom))
    for name, recipe in variants().items():
        x = design(d, recipe[1])
        shape = (3 if voice else 1, len(y))
        z = np.full(shape, np.nan)
        if voice:
            mode = np.full(shape, np.nan)
        else:
            r = design(aux, recipe[1])
            t = np.full(len(aux.g), np.nan)
        thresholds = []
        for i, j, tr, held, w, wh, risk, a, b in items:
            if voice:
                coef = coefficient(
                    x[tr],
                    cy[tr],
                    np.ones(tr.sum()),
                    risk[tr],
                    recipe,
                    np.ones(d.base.shape[1]) / d.base.shape[1],
                    0.012,
                )
            else:
                use = np.r_[tr, w]
                coeff = np.r_[np.full(len(cy), 1.15), np.ones(len(wy))]
                coef = coefficient(
                    np.vstack([x[tr], r[w]]),
                    np.r_[cy[tr], wy[w]],
                    coeff[use],
                    risk[use],
                    recipe,
                    prior(FILE, "clip"),
                    0.005,
                )
            gate = scores(x, coef)[g]
            score = adjust(a, gate, voice)
            if voice:
                alt = adjust(b, gate, True)
                cut = threshold(score[tr[g]], y[tr[g]])[0]
                cut2 = threshold(alt[tr[g]], y[tr[g]])[0]
                mode[i, held[g]] = alt[held[g]] - cut2
            else:
                other = adjust(b, scores(r, coef)[aux.g], False)
                peak = np.maximum.reduceat(other, aux.st)
                cut = homecut(
                    score[tr[g]], y[tr[g]], peak[w], wy[w], other[(w & ~wy)[aux.g]]
                )
                t[wh[aux.g]] = other[wh[aux.g]] - cut
            z[i, held[g]] = score[held[g]] - cut
            thresholds.append(float(cut))
        main = z.mean(0)
        if voice:
            main = styles(main, mode.mean(0), d.g, d.st)["confirmed"]
        if not np.array_equal(np.isfinite(main), k):
            raise ValueError("evaluation mask")
        if (
            custom is None
            and name == "anchor"
            and not np.allclose(main, ref, atol=0.000001, equal_nan=True)
        ):
            raise ValueError(("anchor mismatch", np.nanmax(abs(main - ref))))
        hit = main >= 0
        score = report(y[k], hit[k])
        files = np.maximum.reduceat(main, d.st) >= 0
        summary = {
            "config": recipe,
            "total": score,
            "file": report(cy[k[d.st]], files[k[d.st]]),
            "empty_fp": int((k & ~cy[g] & hit).sum()),
            "unheard_fn": int((k & y & ~files[g]).sum()),
            "cut": thresholds,
        }
        predictions[name] = main
        if not voice:
            good = usable("weak")
            wp = np.maximum.reduceat(t, aux.st)
            if not np.array_equal(np.isfinite(wp), good):
                raise ValueError("weak mask")
            predictions["weak_" + name] = wp
            summary.update(
                weak=report(wy[good], wp[good] >= 0),
                weak_negative_windows=int(((t >= 0) & (good & ~wy)[aux.g]).sum()),
            )
        table[name] = summary
        if custom is not None:
            continue
        print(
            p,
            name,
            *[score[k] for k in ["tp", "fp", "fn"]],
            "empty",
            summary["empty_fp"],
            "missed",
            summary["unheard_fn"],
            "weak fp fn neg-win",
            *(
                [summary["weak"][k] for k in ["fp", "fn"]]
                + [summary["weak_negative_windows"]]
                if not voice
                else []
            ),
            flush=True,
        )
    if custom is not None:
        return table, predictions
    save(table, RES / (p + "_damage34.json"))
    np.savez(MODELS / (p + "_damage34.npz"), **predictions)


def record():
    out = Record(ROOT)
    pairs = []
    for p in ["valid", "cal"]:
        title = p + "_damage34"
        with np.load(MODELS / (title + ".npz")) as data:
            for name in variants():
                out.put(p, name, data[name], [title, name, "total"])
                if p == "cal":
                    out.put("weak", name, data["weak_" + name], [title, name, "weak"])
        for a, b in [
            ("anchor", "square_root"),
            ("anchor", "false_alarm"),
            ("anchor", "duration"),
            ("anchor", "duration_cost"),
            ("anchor", "both"),
            ("both", "both_cost"),
        ]:
            pairs.append((p, a, b))
            if p == "cal":
                pairs.append(("weak", a, b))
    out.finish()
    run(ROOT, pairs, "intervals34")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["valid", "cal", "record"])
    for name in parser.parse_args().parts:
        if name == "record":
            record()
        else:
            evaluate(name)
