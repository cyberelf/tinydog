"""Fit quantized integer voting rules on frozen symbolic features. Training/validation only."""

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from audio4 import R, dump, loadjson
from checks import probes
from compile_gp import measure
from dsp import neighbours, predict, raw, waves
from emit import render
from groups import TRAIN, part
from grow import grow
from prepare6 import index
from runtime import probe_idx
from trial import assess
from windows import compact, describe, pooled

BASIC = [
    0,
    64,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    9,
    11,
    13,
    15,
    17,
    19,
    23,
    27,
    31,
    35,
    39,
    43,
    47,
    51,
    55,
    59,
    63,
    65,
    66,
    67,
]
SMALL = [0, 64, 1, 3, 4, 6, 7, 10, 13, 15, 19, 23, 31, 39, 47, 55, 63, 65, 66, 67]
LARGE = BASIC + [8, 10, 12, 14, 21, 25, 29, 33, 41, 49, 53, 57, 61]
# slope of log odds and relative source weights
PLANS = [
    ((1, 0.10, 0.035, 0.06, 0.025), 0.21, 2.0),
    ((1, 0.32, 0.12, 0.16, 0.11), 0.185, 2.5),
    ((1, 0.75, 0.22, 0.34, 0.21), 0.195, 3.0),
    ((1, 1.35, 0.42, 0.52, 0.38), 0.17, 3.5),
]
HOLD = ["valid", "cal", "probe"]
ALL = [*TRAIN, *HOLD]


@lru_cache
def halves(key, spec=False):
    if key == "probe":
        return raw(probes().reshape(-1, 8000), spec), probe_idx()["right"]
    return waves(key, spec), index(key)["right"]


def specs():
    db = loadjson(R / "features.json")["sets"]

    def take(k, n):
        return [z["tree"] for z in db[k][:n]]

    def combine(*args):
        out = []
        for collection in args:
            for t in collection:
                if t not in out:
                    out.append(t)
        return out

    out = {
        "sprout": (SMALL, take("compact", 2)),
        "bud": (BASIC, take("compact", 4)),
        "sprig": (SMALL, take("compact", 7)),
        "time": (SMALL, take("shape", 3)),
        "motion": (
            BASIC,
            combine(take("compact", 6), take("shape", 6), take("timed", 4)),
        ),
        "delta": (LARGE, combine(take("shape", 6), take("context", 7))),
        "contour": (BASIC, combine(take("compact", 9), take("shape", 12))),
        "plain": (BASIC, take("compact", 1)),
    }

    full = R / "peak_features.json"
    if full.exists():
        trees = loadjson(full)["tiny"]
        peaks = [trees[k]["tree"] for k in (0, 1, 6, 7, 9)]
        out.update(
            pulse=(BASIC, peaks[:3]),
            burst=(SMALL, combine(peaks, take("compact", 4))),
            lagmix=(SMALL, combine(peaks[:2], take("shape", 3))),
            varied=(BASIC, combine(peaks[:3], take("compact", 4), take("shape", 4))),
        )
    spec = R / "spectrum_features.json"
    if spec.is_file():
        db = loadjson(spec)["sets"]
        fixed = [64, 65, *range(24), *range(48, 64), 66, 67, 70, 73, 76, 79]
        out.update(
            spectral=(fixed, take("short", 5)),
            harmonic=(fixed, take("all", 11)),
            focus=(fixed[:26] + fixed[36:], take("short", 2)),
        )
    out["tempo"] = out["motion"]
    return out


def config(name):
    direct, expr = specs()[name]
    return {
        "type": "rules",
        "expr": expr,
        "direct": direct,
        "frame": [],
        "fd": 0,
        "spec": name in ("spectral", "harmonic", "focus"),
        "expand": name in ("spectral", "harmonic", "focus", "tempo"),
    }


def data(cfg):
    f = {}
    w = {}
    for key in ALL:
        x, r = halves(key, cfg.get("spec", False))
        f[key] = compact(x, cfg)
        w[key] = pooled(f[key], r)
        if cfg.get("expand"):
            f[key] = neighbours(f[key])
    return f, w


def window_sample(mats, plan):
    x = []
    y = []
    w = []
    for k, weight in zip(TRAIN, plan):
        p = part(k)
        use = ~p["blocked"]
        x.append(mats[k][use])
        y.append(p["y"][use])
        w.append(np.full(use.sum(), weight, dtype="f"))
    return np.vstack(x), np.concatenate(y), np.concatenate(w)


def frame_fit(f, d, n, recipe, seed):
    rng = np.random.default_rng(seed)
    x = []
    y = []
    w = []
    # Excludes the feature-ranking sources (and mixtures containing them).
    for key, count in zip(
        TRAIN,
        [
            (125000, 41000, 10000, 26000, 12000),
            (115000, 90000, 31000, 65000, 32000),
            (75000, 130000, 49000, 71000, 45000),
        ][recipe],
    ):
        v = part(key)
        mask = np.repeat(v["mask"], 25)
        subset = np.flatnonzero(mask)
        sel = rng.choice(subset, min(len(subset), count), replace=False)
        x.append(f[key][sel])
        truth = v["tags"].ravel()[sel]
        y.append(truth)
        w.append(np.where(truth > 0, 3.0, 1.0).astype("f"))
    return grow(
        np.vstack(x),
        np.concatenate(y),
        np.concatenate(w),
        d,
        n,
        seed,
        lr=0.19 if d <= 4 else 0.16,
        batch=20500,
        try_n=42,
        reg=2.3,
    )


def add_frame(f, w, fr, d):
    return {
        k: np.column_stack([w[k], describe(predict(f[k], fr, d), halves(k)[1])])
        for k in ALL
    }


def scores(mat, cfg, prog, dep):
    n = len(cfg["direct"]) + len(cfg["expr"])
    z = predict(mat, prog, dep)
    z[(mat[:, 0] <= 4) | (mat[:, 3 * n + 1] < 2)] = -32768
    return z


def est_core(cfg, name):
    rng = np.random.default_rng(42)
    nominal = 8
    fake = dict(cfg, wd=3, window=rng.integers(0, 16, size=(nominal, 14)).tolist())
    out = []
    for inline in [False, True]:
        dest = Path("layout_" + name)
        render(dest, fake, -81, 130, inline)
        size = measure(dest)["bytes"]
        out.append((size - 14 * nominal, inline))
    return min(out)


def evaluate_models(base, w, cn, tag, plans, depths, limits, seed):
    out = []
    store = {}
    for d in depths:
        cap = limits[d]
        if cap < 4:
            continue
        for recipe in plans:
            plan, rate, reg = PLANS[recipe]
            rs = seed + recipe * 2029 + d * 157
            x, y, weight = window_sample(w, plan)
            bank = grow(
                x, y, weight, d, cap, rs, lr=rate, batch=16100, try_n=48, reg=reg
            )
            lengths = sorted(
                {
                    cap,
                    max(4, cap - 1),
                    max(4, cap - 3),
                    max(4, int(0.7 * cap)),
                    max(4, cap // 2),
                }
            )
            for length in lengths:
                prog = bank[:length]
                va, ca, pr = [scores(w[k], base, prog, d) for k in HOLD]
                m = assess(va, ca, pr)
                code = f"{cn}_{tag}_d{d}_p{recipe}_n{length}"
                store[code] = prog
                out.append(
                    dict(
                        m,
                        id=code,
                        depth=d,
                        model=cn,
                        frame_key=tag,
                        recipe=recipe,
                        count=length,
                        seed=rs,
                    )
                )
    return out, store


def run(name):
    extra = name in ["pulse", "burst", "lagmix", "varied"]
    small = extra or name in ["sprout", "bud", "sprig", "time", "plain"]
    base = config(name)
    view = f"{len(base['direct'])}+{len(base['expr'])}"
    print("build", name, view, flush=True)
    f, w = data(base)
    items = []
    packed = {}
    layouts = {}
    choices = (
        [("micro", 1024, 0, 0, 0)]
        if small
        else [
            ("four", 4096, 3, 68, 1),
            ("four", 4096, 4, 54, 2),
            ("eight", 8192, 4, 155, 1),
            ("eight", 8192, 5, 90, 2),
            ("eight", 8192, 4, 188, 0),
        ]
    )
    if base.get("spec"):
        choices = [
            ("four", 4096, 3, 24, 0),
            ("four", 4096, 3, 40, 2),
            ("eight", 8192, 4, 110, 0),
            ("eight", 8192, 4, 124, 1),
            ("eight", 8192, 5, 67, 2),
            ("eight", 8192, 3, 170, 1),
        ]
    for idx, (tier, budget, fd, fn, recipe) in enumerate(choices):
        tag = f"{tier}_{idx}"
        seed = 10991 + idx * 4063
        cfg = dict(base, fd=fd)
        if fn:
            rules = frame_fit(f, fd, fn, recipe, seed)
            cfg["frame"] = rules.tolist()
            mat = add_frame(f, w, rules, fd)
            packed["frame_" + tag] = rules
        else:
            mat = w
        core, inline = est_core(cfg, name)
        depths = [2, 3, 4] if not fn else [3, 4]
        limits = {d: min((budget - core) // (2 * d + (1 << d)), 180) for d in depths}
        if extra:
            # See if dropping unused feature computations lets a longer prefix fit.
            limits = {2: 42, 3: 26, 4: 16}
        print(tag, core, "inline", inline, "limits", limits, flush=True)
        layout = {
            "budget": budget,
            "core": core,
            "inline": inline,
            "fd": fd,
            "fn": fn,
            "frame_seed": seed,
            "frame_recipe": recipe,
            "tier": tier,
        }
        layouts[tag] = layout
        rows, data_bank = evaluate_models(
            cfg,
            mat,
            name,
            tag,
            range(4) if not fn else [0, 1, 2, 3],
            depths,
            limits,
            seed + 891,
        )
        packed.update(data_bank)
        items.extend(rows)
        if rows:
            best = max(
                (q for q in rows if q["passed"]),
                key=lambda a: a["utility"],
                default=None,
            )
            if best:
                print(
                    "leader",
                    best["id"],
                    best["utility"],
                    best["valid"]["f1"],
                    best["cal"]["f1"],
                    flush=True,
                )
        del mat
    dump(
        Path("search_" + name + ".json"),
        {"config": base, "layouts": layouts, "candidates": items},
    )
    np.savez_compressed("learned_" + name + ".npz", **packed)
    print("done", name, len(items), time.strftime("%T"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    for key in parser.parse_args().sets:
        run(key)
