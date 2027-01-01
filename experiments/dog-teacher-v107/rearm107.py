"""Ablate notification rearming while keeping the reference episodes unchanged."""

import argparse
from pathlib import Path
import json
import numpy as np
from causal104 import TMP as BASE, RES as REPORT
from delay106 import profile
from event102 import EPS, Alert, count_file, summarize, alarms
from rolling103 import DEV
from run104 import scores
from score103 import development

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TMP = Path("local107")
GAPS = (0.4, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0)


def trigger(d, fire, hold, gap):
    # A subthreshold signal is allowed to keep the notification active
    # only after a trigger. A long gap in the extension signal resets it.
    use = np.flatnonzero(fire | hold)
    if not len(use):
        return use
    first = (d.g[use[1:]] != d.g[use[:-1]]) | (
        d.times[use[1:] - 1] - d.times[use[:-1]] >= gap - EPS
    )
    sections = np.r_[0, first.cumsum()]
    high = fire[use]
    section = sections[high]
    return (
        use[high][np.r_[True, np.diff(section) > 0]]
        if len(section)
        else np.array([], dtype=int)
    )


def sequential(times, fire, hold, gap):
    out = []
    last = None
    prev = -1.0
    for v, x, y in zip(times, fire, hold, strict=True):
        if last is not None and prev - last >= gap - EPS:
            last = None
        if x and last is None:
            out.append(float(v))
        if x or (y and last is not None):
            last = v
        prev = v
    return out


def verify():
    rng = np.random.default_rng(10701)
    from score103 import build

    n = rng.integers(1, 160000, 220)
    d = build("synthetic", n, (n + 1599) // 1600, [[] for _ in n], np.zeros(len(n)))
    total = 0
    for gap in GAPS:
        for p in [0.0, 0.03, 0.22, 1.0]:
            a = rng.random(len(d.g)) < p
            b = rng.random(len(d.g)) < 0.08
            raw = trigger(d, a, b, gap)
            plain = trigger(d, a, a, gap)
            for i in range(len(n)):
                ix = slice(d.starts[i], d.starts[i] + d.cnt[i])
                u = sequential(d.times[ix], a[ix], b[ix], gap)
                z = [k.sent for k in alarms(d.times[ix], a[ix], gap=gap)]
                if (
                    list(d.times[raw[d.g[raw] == i]]) != u
                    or list(d.times[plain[d.g[plain] == i]]) != z
                ):
                    raise ValueError("streaming mismatch")
                total += 1
    return total


def score(d, locations):
    out = []
    for j in np.flatnonzero(d.fold >= 0):
        x = locations[d.g[locations] == j]
        out.append(
            count_file(
                d.truth[j],
                d.n[j] / 16000,
                [Alert(float(v), float(v)) for v in d.times[x]],
            )
        )
    return summarize(out)


def policies(d, z, cut, u):
    a = z >= cut
    frames, recent, context, call, onset, first = u.T
    for gap in GAPS:
        yield "standard_" + str(gap), trigger(d, a, a, gap)
    before = np.maximum(d.starts[d.g], np.arange(len(z)) - 1)
    certain = (a & (z >= cut + 0.7)) | (a & a[before] & (before < np.arange(len(z))))
    present = np.maximum(frames, recent) > 0.0
    decline = z < z[before] - 0.25
    for gap in (0.7, 1.0, 1.2, 1.5):
        suffix = "_" + str(gap)
        yield "strong" + suffix, trigger(d, certain, certain, gap)
        yield "active" + suffix, trigger(d, a, present, gap)
        yield "extend" + suffix, trigger(d, a, z > cut - 0.75, gap)
        yield "agree" + suffix, trigger(d, certain, present | a, gap)
        yield "rising" + suffix, trigger(d, a & ~decline, a, gap)


def run(part, title, models):
    d, _, _ = development(part)
    cuts = json.loads((REPORT / f"{title}_{part}.json").read_text())
    bank = {}
    metrics = {}
    with np.load(BASE / f"{title}_{part}_raw.npz") as f:
        for k in models:
            x = f[k]
            z = scores(x)["start"]
            row = cuts[k + "_start"]
            c = np.array(row["cuts"])[d.fold[d.g]]
            if z.shape != c.shape:
                raise ValueError("calibration")
            ms = {}
            for name, idx in policies(d, z, c, x):
                result = score(d, idx)
                ms[name] = result
                bank[k + "_" + name] = idx
                if name == "standard_1.5":
                    if (
                        row["metrics"] != result["metrics"]
                        or row["fast"] != result["fast"]
                    ):
                        raise ValueError("baseline")
                if name.startswith("standard_"):
                    v = result["metrics"]
                    print(
                        part,
                        k,
                        name,
                        v["tp"],
                        v["fp"],
                        v["fn"],
                        result["fast"],
                        flush=True,
                    )
            metrics[k] = ms
    RES.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)
    (RES / f"{title}_{part}.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    np.savez(TMP / f"{title}_{part}.npz", **bank)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--parts", nargs="+", choices=DEV, required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        print("synthetic cases", verify(), flush=True)
    for p in a.parts:
        run(p, a.title, a.models)
