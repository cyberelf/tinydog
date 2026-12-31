"""Audit end-to-end inference on a reproducible sample without using labels."""

import sys
from pathlib import Path

import numpy as np

from blind import signal, sources, windows
from data import R, write
from inference import Pipeline, combine, config
from predict3 import modes
from scene import stream


def audit(k, cfg):
    d = dict(np.load(R / (k + "_scores.npz")))
    paths = d["paths"]
    files = np.unique(paths)
    rng = np.random.default_rng(392)
    selected = set(rng.choice(files, 14, replace=False).tolist())
    main = "single" if k == "clips" else "context"
    z = d["v3_" + main]
    t = cfg[main]["threshold"]
    selected.update(paths[np.argsort(abs(z - t))[:4]].tolist())
    if k == "test":
        seq = ((p, signal(Path(p))) for p in sorted(selected))
    elif k == "fresh":
        seq = stream("fresh")
    else:
        seq = sources(k)
    keys = {kk for m in modes(k) for kk in cfg[m]["weights"]}
    pipe = Pipeline(sorted(keys))
    seen = set()
    delta = {m: [] for m in modes(k)}
    flips = {m: 0 for m in modes(k)}
    for p, w in seq:
        if p not in selected:
            continue
        seen.add(p)
        ix = paths == p
        a = np.stack([v for _, v in windows(w)])
        assert len(a) == ix.sum()
        out = pipe.scores(a, np.zeros(len(a), int))
        for mode in modes(k):
            z = combine(cfg[mode]["weights"], out)
            cached = d["v3_" + mode][ix]
            cut = cfg[mode]["threshold"]
            delta[mode].extend(abs(z - cached))
            flips[mode] += int(((z >= cut) != (cached >= cut)).sum())
        if seen == selected:
            break
    assert seen == selected
    item = {
        "files": sorted(selected),
        "windows": len(delta[main]),
        "flips": flips,
        "max_error": {m: float(max(v)) for m, v in delta.items()},
    }
    print(k, len(seen), item["windows"], flips, item["max_error"], flush=True)
    write(k + "_audio_check.json", item)


if __name__ == "__main__":
    cfg = config()
    for k in sys.argv[1:] or ["test", "desed", "clips", "fresh"]:
        audit(k, cfg)
