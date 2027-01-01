"""Acoustic prompts and exact within-file frame to decision mapping in sample units."""

from pathlib import Path

import numpy as np
from encode93 import layout93, read93
from fit12 import boundaries
from prompts93 import FAMILY, LABELS

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TEMP = Path("local95")


def timed(n, offsets, group, starts, rate=640):
    # At 16 kHz the 0.5 s hop is 12.5 frames if the source is at 25 Hz.
    left = (np.arange(len(group)) - starts[group]) * 8000
    right = np.minimum(n[group], left + 16000)
    if (right <= left).any() or np.any((right - left < 16000) & (n[group] >= 16000)):
        raise ValueError("incomplete")
    loc = left[:, None] // rate + np.arange((16000 + 2 * rate - 2) // rate)
    a = loc * rate
    w = np.maximum(
        0, np.minimum(right[:, None], a + rate) - np.maximum(left[:, None], a)
    )
    if not np.array_equal(w.sum(1), right - left):
        raise ValueError("sampling")
    loc = np.minimum(offsets[group, None] + loc, offsets[group + 1, None] - 1)
    if np.any(loc < offsets[group, None]) or np.any(loc >= offsets[group + 1, None]):
        raise ValueError("cross-recording")
    return loc, w.astype("f") / rate


def align(p, step=640):
    g, st = boundaries(p)
    n, f, h = layout93(p)
    return timed(n, {640: f, 1600: h}[step], g, st, step)


def families(raw):
    if raw.shape[1] != len(FAMILY) or not np.isfinite(raw).all():
        raise ValueError("raw")
    select = np.array(FAMILY)
    out = []
    for j in range(len(LABELS)):
        x = raw[:, select == j]
        out.append(0.6 * x.max(1) + 0.4 * x.mean(1))
    return np.column_stack(out)


def compare(value, voice):
    bank = dict(zip(LABELS, value.T, strict=True))

    def best(*keys):
        return np.maximum.reduce([bank[k] for k in keys])

    bark = best("bark", "yip")
    vocal = best("bark", "yip", "howl", "whine", "growl")
    air = best("pant", "sniff")
    general = bank["dog"]
    confuser = best(
        "other",
        "cat",
        "speech",
        "emotion",
        "outdoor",
        "impact",
        "cough",
        "breath",
        "indoor",
    )
    animal = best("cat", "other")
    breath = best("breath", "cough")
    negative = np.maximum(confuser, air) if voice else confuser
    pos = (
        np.maximum(vocal, general)
        if voice
        else np.maximum.reduce([vocal, general, air])
    )
    p = 0.5 * (vocal + general)
    air_term = air - 0.42 * breath - 0.10 * confuser
    vocal_term = (
        0.65 * vocal
        + 0.35 * general
        - 0.22 * animal
        - 0.18 * negative
        - 0.12 * bank["emotion"]
    )
    broad = 0.5 * (air + general) - 0.28 * breath - 0.24 * confuser
    match = vocal_term if voice else np.maximum(vocal_term, broad)
    score = 0.70 * pos + 0.30 * general - 0.25 * negative
    return dict(
        dog=general,
        bark=bark,
        vocal=vocal,
        paired=p,
        raw=pos,
        contrast=pos - negative,
        animal=pos - animal * 0.45,
        veto=pos - negative * 0.42,
        main=score,
        matched=match,
        respiration=air_term,
    )


def pool(z, idx, w):
    vals = z[idx].astype("f")
    peak = np.where(w > 0, vals, -np.inf).max(1)
    mean = (vals * w).sum(1) / w.sum(1)
    # A boundary frame covering only half of a decision contributes only half of the evidence mass.
    top = (np.exp((vals - peak[:, None]).clip(-45, 15)) * w).sum(1) / w.sum(1)
    log_mean = peak + np.log(top)
    return peak, mean, log_mean


def score95(p):
    x = read93(p, "logit")
    data = families(x)
    idx, w = align(p)
    result = {}
    for k, z in compare(data, p == "valid").items():
        a, b, c = pool(z, idx, w)
        result[k] = 0.55 * a + 0.45 * c
        if k in ("matched", "main", "raw"):
            result[k + "_peak"] = a
            result[k + "_mean"] = b
            result[k + "_soft"] = c
    return result
