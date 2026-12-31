"""Select programs using measurements on ESP32, validation and household calibration only."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from audio4 import R, dump, loadjson
from compile_gp import measure
from discover import fmt
from emit import render
from fit import HOLD, PLANS, add_frame, data, frame_fit, halves, scores, window_sample
from grow import grow
from trial import assess, tier_sort
from windows import evaluate

NAMES = [
    "sprout",
    "bud",
    "sprig",
    "time",
    "plain",
    "motion",
    "delta",
    "contour",
    "spectral",
    "harmonic",
    "focus",
    "tempo",
    "pulse",
    "burst",
    "lagmix",
    "varied",
]
BUDGET = {"tiny": 256, "micro": 1024, "four": 4096, "eight": 8192}


def trim(original):
    # Leaf vote tables stay untouched. Remap the feature slots referenced by each comparison.
    cfg = deepcopy(original)
    d = len(cfg["direct"])
    n = d + len(cfg["expr"])
    used = {0, 1}

    def slots(field, depth):
        for row in cfg[field]:
            for j in range(0, 2 * cfg[depth], 2):
                yield row, j

    voice = False
    for row, j in slots("window", "wd"):
        if row[j] < 4 * n:
            used.add(row[j] % n)
        else:
            voice = True
    if not voice:
        cfg.update(frame=[], fd=0)
    for row, j in slots("frame", "fd"):
        used.add(row[j] % n)
    keep = sorted(used)
    m = len(keep)
    for tag, depth in [("window", "wd"), ("frame", "fd")]:
        for row, j in slots(tag, depth):
            k = row[j]
            row[j] = (
                (k // n) * m + keep.index(k % n) if k < 4 * n else 4 * m + (k - 4 * n)
            )
    cfg["direct"] = [cfg["direct"][k] for k in keep if k < d]
    cfg["expr"] = [cfg["expr"][k - d] for k in keep if k >= d]
    return cfg


def from_row(row, book):
    spec = book[row["model"]]
    base = spec["config"]
    layout = spec["layouts"][row["frame_key"]]
    with np.load("learned_" + row["model"] + ".npz") as z:
        out = dict(base, wd=row["depth"], window=z[row["id"]].tolist(), fd=layout["fd"])
        if layout["fn"]:
            out["frame"] = z["frame_" + row["frame_key"]].tolist()
    return out, layout


def attempt(row, cfg, budget, prefer_ram=True):
    best = None
    original = cfg
    cfg = trim(original)
    for inline in [False, True]:
        for moment in (
            [False, True] if not cfg["frame"] and not cfg.get("spec") else [False]
        ):
            v = dict(cfg, moments=moment)
            state = render(
                "candidate", v, row["threshold"], row["home_threshold"], inline
            )
            obj = measure("candidate")
            b = obj["bytes"]
            if b > budget:
                continue
            rank = (state, b) if prefer_ram else (b, state)
            current = {
                "bytes": b,
                "state": state,
                "cfg": v,
                "inline": inline,
                "stack_upper": obj["stack_upper"],
            }
            if not best or rank < best[0]:
                best = (rank, current)
    if best is None:
        return None
    if original["expr"] and not cfg["expr"]:
        return None
    for key in HOLD:
        f, r = halves(key, original.get("spec", False))
        assert np.array_equal(evaluate(f, r, original), evaluate(f, r, cfg))
    return best[1]


def unmodified(m, layout, template):
    # Same width, depths, training frame/window indices, random seeds, sample weights and rule counts.
    cfg = deepcopy(template)
    spec = cfg.get("spec", False)
    available = [j for j in range(80 if spec else 64) if j not in cfg["direct"]]
    size = len(cfg["expr"])
    extra = [available[k] for k in np.linspace(0, len(available) - 1, size, dtype=int)]
    assert len(set(extra)) == size
    cfg["direct"] += extra
    cfg["expr"] = []
    f, w = data(cfg)
    if layout["fn"]:
        fr = frame_fit(
            f, layout["fd"], layout["fn"], layout["frame_recipe"], layout["frame_seed"]
        )
        w = add_frame(f, w, fr, layout["fd"])
        cfg["frame"] = fr.tolist()
    plan, rate, reg = PLANS[m["recipe"]]
    x, y, weight = window_sample(w, plan)
    prog = grow(
        x,
        y,
        weight,
        m["depth"],
        m["count"],
        m["seed"],
        lr=rate,
        batch=16100,
        try_n=48,
        reg=reg,
    )
    cfg["window"] = prog.tolist()
    item = assess(*(scores(w[k], cfg, prog, m["depth"]) for k in HOLD))
    info = attempt(item, cfg, 99999)
    return dict(
        item, **info, id="fixed_" + m["id"], replacement=extra, kind="matched_control"
    )


def pick(tier, book):
    budget = BUDGET[tier]
    all_rows = [
        v
        for model in book.values()
        for v in model["candidates"]
        if v["frame_key"].startswith(tier)
    ]
    for group in tier_sort(all_rows):
        feasible = []
        for v in group:
            original, layout = from_row(v, book)
            info = attempt(v, original, budget)
            if info:
                feasible.append((dict(v, **info), layout, original))
        if feasible:
            item, layout, original = min(
                feasible, key=lambda a: (a[0]["bytes"], -a[0]["utility"])
            )
            cfg = item["cfg"]
            item["layout"] = layout
            item["kind"] = "symbolic"
            item["formulas"] = [fmt(t, cfg.get("spec", False)) for t in cfg["expr"]]
            item["before_trim"] = {k: len(original[k]) for k in ("direct", "expr")}
            print(
                "chosen",
                tier,
                item["id"],
                item["bytes"],
                item["state"],
                item["valid"]["f1"],
                item["cal"]["f1"],
                len(cfg["expr"]),
                flush=True,
            )
            ctrl = unmodified(item, layout, original)
            print(
                "matched control",
                tier,
                ctrl["bytes"],
                ctrl["valid"]["f1"],
                ctrl["cal"]["f1"],
                ctrl["passed"],
                flush=True,
            )
            return item, ctrl
    raise ValueError("no candidate fits " + tier)


def main():
    book = {n: loadjson("search_" + n + ".json") for n in NAMES}
    (R / "readouts.json").write_text(json.dumps(book, separators=(",", ":")))
    tiny = loadjson("picked_tiny.json")
    chosen = {"tiny": dict(tiny, kind="single_formula", inline=False)}
    for tier in ["micro", "four", "eight"]:
        item, ctrl = pick(tier, book)
        chosen[tier] = item
        chosen["fixed_" + tier] = ctrl
    dump(Path("picked.json"), chosen)


if __name__ == "__main__":
    main()
