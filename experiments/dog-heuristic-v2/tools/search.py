"""Evolve actual arithmetic expressions over raw lag measurements and past frames."""

import itertools
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audio4 import ROOT, R, dump
from dsp import waves
from groups import TRAIN, part

# Terminal count, maximum binary operations, allowed operator count.
# The 64 raw lags are selected as part of each syntax tree, not fixed at export time.
GRAMMARS = {
    "short": (64, 4, 8),
    "lags": (64, 8, 9),
    "shape": (68, 10, 9),
    "time": (80, 16, 9),
}
PROFILES = [
    ((0.83, 0.12, 0, 0.05, 0), (0.78, 0.14, 0.02, 0.04, 0.02)),
    ((0.60, 0.35, 0, 0.05, 0), (0.46, 0.31, 0.09, 0.05, 0.09)),
    ((0.48, 0.41, 0, 0.11, 0), (0.31, 0.30, 0.17, 0.09, 0.13)),
    ((0.27, 0.60, 0, 0.13, 0), (0.18, 0.49, 0.17, 0.06, 0.10)),
]


def compile_search():
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-ffp-contract=off",
            "-O3",
            ROOT / "tools/forest.cpp",
            "-o",
            "forest",
        ],
        check=True,
    )


def make_panels(data, labels, pool, size=32000):
    for j, plan in enumerate(PROFILES):
        rng = np.random.default_rng(103641 + 54 * j)
        batches = []
        for target, factors in zip((1, 0), plan):
            a = []
            for k, rate in zip(TRAIN, factors):
                if not rate:
                    continue
                idx = np.flatnonzero((labels[k] == target) & pool[k])
                ids = rng.choice(idx, round(size * rate))
                a.append(data[k][ids])
            block = np.vstack(a)
            assert len(block) == size
            batches.append(block)
        x = np.vstack(batches)
        assert x.shape[1] <= 256 and x.dtype == np.uint8
        with open(f"panel{j}.bin", "wb") as f:
            np.array([size, x.shape[1]], dtype="i").tofile(f)
            x.tofile(f)


def frame_panels(spec):
    data = {k: waves(k, spec).reshape(-1, 80) for k in TRAIN}
    labels = {k: part(k)["tags"].ravel() for k in TRAIN}
    pool = {k: np.repeat(part(k)["mask"], 25) for k in TRAIN}
    make_panels(data, labels, pool)


def job(task):
    key, shape, i = task
    seed = 600017 + i * 107 + shape[1] * 350
    dest = Path("log_" + key + "_" + str(i) + ".tsv")
    params = [
        Path("./forest").resolve(),
        f"panel{i % 4}.bin",
        dest,
        seed,
        *shape,
        3000,
        [0.8, 1.4, 2.2, 3.3][(i // 4) % 4],
    ]
    if key.startswith("peak_"):
        params.append("window")
    subprocess.run(list(map(str, params)), check=True)
    trace = []
    hall = []
    for row in dest.read_text().splitlines():
        g, v, b, *t = row.split()
        gene = list(map(int, t))
        if int(g) < 0:
            hall.append([float(v), gene])
        else:
            trace.append([int(g), float(v), float(b), gene])
    assert (
        len(trace) == 151
        and trace[-1][0] == 3000
        and all(a[2] <= b[2] for a, b in itertools.pairwise(trace))
    )
    return {
        "family": key,
        "seed": seed,
        "panel": i % 4,
        "penalty_on_negative_variance": params[8],
        "trace": trace,
        "hall": hall,
    }


def run(spec=False):
    grammars = {"band": (80, 6, 9), "timbre": (80, 13, 9)} if spec else GRAMMARS
    prefix = "spectrum_" if spec else ""
    compile_search()
    frame_panels(spec)
    tasks = [(key, shape, i) for key, shape in grammars.items() for i in range(32)]
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(job, tasks):
            results.append(row)
            if len(results) % 8 == 0:
                print(
                    "evolution",
                    len(results),
                    row["family"],
                    time.strftime("%T"),
                    flush=True,
                )
    dest = R / (prefix + "evolution.json")
    dest.write_text(json.dumps(results, separators=(",", ":")))
    dump(
        R / (prefix + "search_counts.json"),
        {
            "grammars": grammars,
            "seeds_per_grammar": 32,
            "runs": len(results),
            "generations": 3000,
            "initial": 10000,
            "per_generation": 128,
            "proposal_evaluations": len(results) * (10000 + 128 * 3000),
            "audit_period": 20,
            "mini_samples": 512,
            "large_panel_samples": 8192,
        },
    )


if __name__ == "__main__":
    import sys

    run("--spectrum" in sys.argv)
