"""Second search. Directly reward the maximum across a complete 50-frame window."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from audio4 import R, dump
from checks import probes
from discover import auc, fmt, held, simplify
from dsp import expressions, raw, waves
from groups import TRAIN, part
from search import PROFILES, compile_search, job


def panels():
    f = {k: waves(k)[:, :, :64] for k in TRAIN}
    test = raw(probes().reshape(-1, 8000))[:, :, :64].reshape(-1, 50, 64)
    for j, plan in enumerate(PROFILES):
        rng = np.random.default_rng(671312 + 47 * j)
        with open(f"panel{j}.bin", "wb") as stream:
            np.array([8000, 64], dtype="i").tofile(stream)
            for target, mix in zip([1, 0], plan):
                for k, ratio in zip(TRAIN, mix):
                    if ratio:
                        v = part(k)
                        idx = np.flatnonzero((v["y"] == target) & ~v["blocked"])
                        r = v["right"][rng.choice(idx, round(8000 * ratio))]
                        frames = f[k][np.stack([r - 1, r], 1)].reshape(-1, 50, 64)
                        if not target:
                            frames[::18] = test[
                                rng.integers(0, len(test), len(frames[::18]))
                            ]
                        frames.tofile(stream)


def rank(results):
    trees = {}
    for row in results:
        for code in [e[1] for e in row["hall"][:6]] + [
            p[3] for p in row["trace"][::25]
        ]:
            t = simplify(code)
            if 3 <= len(t) <= 19 and min(t) < 64:
                trees.setdefault(t, [row["family"], row["seed"]])
    data = [held(k, False) for k in ("train", "room")]
    keys = list(trees)
    scores = []
    for j in range(0, len(keys), 48):
        codes = keys[j : j + 48]
        by = []
        for d in data:
            m = expressions(d["f"], codes).reshape(-1, 25, len(codes)).max(1)
            r = d["right"]
            v = np.maximum(m[r], m[r - 1])
            by.append([auc(c, d["y"]) for c in v.T])
        for tree, a, b in zip(codes, *by):
            scores.append(
                {
                    "tree": list(tree),
                    "formula": fmt(tree),
                    "source": trees[tree],
                    "window_auc": [a, b],
                    "rank": 0.72 * a + 0.28 * b - 0.001 * (len(tree) // 2),
                }
            )
    uniq = {}
    for a in sorted(scores, key=lambda t: -t["rank"]):
        uniq.setdefault(tuple(a["window_auc"]), a)
    ordered = list(uniq.values())
    dump(
        R / "peak_features.json",
        {
            "archive": len(keys),
            "tiny": ordered[:96]
            + [v for v in ordered[96:] if len(v["tree"]) <= 9][:32],
        },
    )
    print("retained", len(keys), "top", ordered[0])


def main():
    compile_search()
    panels()
    runs = []
    for key, size in [("peak_short", 4), ("peak_complex", 9)]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(job, [(key, (64, size, 9), i) for i in range(32)]):
                runs.append(row)
                if len(runs) % 8 == 0:
                    print(
                        "full-window searches",
                        len(runs),
                        time.strftime("%T"),
                        flush=True,
                    )
    (R / "peak_evolution.json").write_text(json.dumps(runs, separators=(",", ":")))
    dump(
        R / "peak_search_counts.json",
        {
            "runs": len(runs),
            "generations": 3000,
            "initial": 10000,
            "per_generation": 128,
            "proposal_evaluations": len(runs) * (10000 + 128 * 3000),
            "audit_period": 20,
            "mini_windows": 96,
            "large_panel_windows": 1024,
        },
    )
    rank(runs)


if __name__ == "__main__":
    main()
