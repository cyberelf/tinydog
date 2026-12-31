"""Calibrate a persistent alert separately from instantaneous detection.

An alert needs n consecutive above-threshold scores, with n set on the 200
validation recordings. At most one hit is counted in a recording.
"""

import json
from collections import defaultdict

import numpy as np
from audio_data import ROOT, R, feat, read, wave
from evaluate import detect
from predict import combine, predict, windows
from temporal import PROFILES


def compute(split):
    paths = defaultdict(list)
    for r in read("windows.csv"):
        if r["breed"] == "-1" and r["split"] == str(split):
            paths[r["path"]].append(int(r["dog"]))
    assert len(paths) == {6: 200, -1: 345}[split]
    y = np.array([any(x) for x in paths.values()])
    frames = []
    count = []
    for p in paths:
        t, a = windows(wave(p))
        frames.extend(a)
        count.append(len(t))
    x = np.concatenate(
        [feat(np.stack(frames[j : j + 64])) for j in range(0, len(frames), 64)]
    )
    scores = {}
    for key, f in PROFILES.items():
        spec = json.loads((ROOT / f).read_text())
        s, _ = combine(spec, predict(spec, x, "detector"))
        scores[key] = s
    saved = dict(count=count, y=y, path=list(paths), **scores)
    # Publish only scores and recording identifiers, never raw audio.
    np.savez_compressed(
        R / ("alert_eval.npz" if split == -1 else "alert_dev.npz"), **saved
    )
    return saved


def aggregate(scores, count, n):
    return np.asarray(
        [
            np.lib.stride_tricks.sliding_window_view(a, n).min(1).max()
            if len(a) >= n
            else -np.inf
            for a in np.split(scores, np.cumsum(count)[:-1])
        ]
    )


def calibrate():
    val = compute(6)
    configs = {}
    for key in PROFILES:
        options = []
        for n in [1, 2, 3, 4, 5]:
            z = aggregate(val[key], val["count"], n)
            cuts = np.unique(z[np.isfinite(z)])
            for c in (cuts[1:] + cuts[:-1]) / 2:
                m = detect(z, c, val["y"])
                options.append(dict(n=n, **m))
        # Target balanced precision and recall. Break ties with F1, then latency.
        configs[key] = max(
            options, key=lambda m: (min(m["recall"], m["precision"]), m["f1"], -m["n"])
        )
        print(key, "validation", configs[key], flush=True)
    (R / "alerts.json").write_text(json.dumps(configs, indent=2) + "\n")
    return configs


def evaluate():
    configs = json.loads((R / "alerts.json").read_text())
    test = compute(-1)
    out = {}
    for key, m in configs.items():
        z = aggregate(test[key], test["count"], m["n"])
        out[key] = dict(n=m["n"], **detect(z, m["threshold"], test["y"]))
        print(key, "evaluation", out[key])
    (R / "alert_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    {"calibrate": calibrate, "evaluate": evaluate}[sys.argv[1]]()
