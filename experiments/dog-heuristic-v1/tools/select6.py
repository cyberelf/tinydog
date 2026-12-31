"""Choose fixed operating points only from the official Barkopedia validation split."""

import math
import sys
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np
from audio4 import loadjson
from dsp import attach, bridge, expand, pooled, predict, ptr
from metrics import choose, desc
from samples import base, part
from seeds import FRAME, frame_bank


def utc():
    return datetime.now(UTC).isoformat()


def spec_of(name):
    return {"nano": 2, "micro": 0}.get(name, 1)


def probes():
    x = np.zeros((8, 16000), dtype="i2")
    for i, v in enumerate([0, 512, -32768, 32767]):
        x[i] = v
    x[4, 6700] = 32767
    x[5] = np.rint(10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
    x[6] = np.random.default_rng(612).integers(-5000, 5001, size=16000)
    x[7, ::2] = -32768
    x[7, 1::2] = 32767
    return x


def compute(f, r, spec, fr=None, fd=None):
    x = pooled(f, r, spec)
    if spec == 1:
        score = predict(expand(f, spec), fr, fd)
        q = np.clip(128 + (score >> 3), 0, 255).astype("u1")
        attach(x, q, r)
    return x


def probe_features(spec, fr=None, fd=None):
    raw = probes()
    f = np.empty((2 * len(raw), 25, (16, 80, 8)[spec]), dtype="u1")
    bridge(spec).extract(ptr(raw), ptr(f), len(f))
    return compute(f, np.arange(1, len(f), 2, dtype="i"), spec, fr, fd)


@lru_cache
def validation(name, n):
    spec = spec_of(name)
    x = base("valid", spec)
    fr = fd = None
    if n:
        x[:, 240:] = np.load(f"aux_valid_{name}_{n}.npy")
        fr = frame_bank(name)[:n]
        fd = FRAME[name][0]
    return x, probe_features(spec, fr, fd)


def decisions(x, rules, d, name):
    z = predict(x, rules, d)
    if name == "nano":
        z[x[:, 7] <= 4] = -32768
    elif name == "micro":
        z[x[:, 56] < 2] = -32768
    return z


def assess(tier):
    data = part("valid")
    bank = np.load("pool_" + tier + ".npz")
    result = []
    for item in loadjson("candidates_" + tier + ".json"):
        x, h = validation(item["bank"], item["frames"])
        rules = bank[item["id"]]

        def score(x, rules=rules, item=item):
            return decisions(x, rules, item["depth"], item["bank"])

        y = data["y"]
        z = score(x)
        m = choose(z, y)
        t = math.ceil(m["threshold"])
        m["threshold"] = t
        probe = (score(h) >= t).astype("i").tolist()
        # Prefer balanced precision/recall, with AP as a smooth secondary metric.
        utility = 0.8 * m["balanced"] + 0.2 * m["ap"]
        result.append(dict(item, valid=m, probes=probe, utility=utility))
    return sorted(result, key=lambda x: -x["utility"])


if __name__ == "__main__":
    for tier in sys.argv[1:]:
        items = assess(tier)
        print(tier, len(items))
        for subset in [items, [v for v in items if v["kind"] == "evolved"]]:
            for a in subset[:3]:
                print(a["id"], desc(a["valid"]), a["code_bytes"], a["probes"])


def arithmetic_candidates(peak=False):
    from dsp import frames
    from pico import paired, rate

    v = part("valid")
    s = probes()
    ff = np.empty((2 * len(s), 25, 8), dtype="u1")
    bridge(2).extract(ptr(s), ptr(ff), len(ff))
    candidates = []
    for row in loadjson("peak.json" if peak else "arithmetic.json"):
        g = row["gene"]
        z = rate(paired(frames("valid", 2), v["right"]), g)
        if peak:
            z = z // 50
        m = choose(z, v["y"])
        m["threshold"] = math.ceil(m["threshold"])
        checks = (
            (
                rate(paired(ff, np.arange(1, len(ff), 2)), g) // (50 if peak else 1)
                >= m["threshold"]
            )
            .astype(int)
            .tolist()
        )
        candidates.append(
            {
                "id": "expr_" + str(row["seed"]),
                "tier": "peak" if peak else "pico",
                "kind": "evolved",
                "bank": "pico",
                "gene": g,
                "code_bytes": 16 if peak else 19,
                "valid": m,
                "probes": checks,
                "utility": 0.8 * m["balanced"] + 0.2 * m["ap"],
            }
        )
    return sorted(candidates, key=lambda x: -x["utility"])
