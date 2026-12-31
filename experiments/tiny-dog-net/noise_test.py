"""Stress test only. Mix held-out dog and negative windows at defined RMS ratios."""

import csv
import json

import numpy as np
from common import MODELS, RESULTS
from export import run
from prepare import center, features, wave


def main():
    name = json.loads((RESULTS / "selection.json").read_text())["chosen"]
    m = json.loads((RESULTS / "metrics.json").read_text())[name]
    rows = list(csv.DictReader((RESULTS / "windows.csv").open()))
    ix = [j for j, r in enumerate(rows) if r["split"] == "-1" and r["tag"] == "breed"]
    bg = [
        j for j, r in enumerate(rows) if r["split"] == "-1" and r["tag"] == "background"
    ]
    rng = np.random.default_rng(670)
    signals = []
    noises = []
    labels = []
    for j in ix:
        x = center(wave(rows[j]["path"]))
        if np.sqrt((x * x).mean()) < 1.0e-6:
            continue
        for k in rng.choice(bg, 100):
            r = rows[k]
            off = int(r["offset"])
            a = wave(r["path"])[off : off + 16000]
            if len(a) == 16000 and np.sqrt((a * a).mean()) > 1e-4:
                break
        else:
            raise RuntimeError("no noise")
        signals.append(x)
        noises.append(a)
        labels.append(int(rows[j]["breed"]))
    x = np.stack(signals)
    noise = np.stack(noises)
    rms = lambda a: np.sqrt(np.mean(a * a, axis=1, keepdims=True))
    noise = noise * rms(x) / rms(noise)
    out = {}
    for key, gain in [("original", 0.0), ("10dB", 10 ** (-10 / 20)), ("0dB", 1.0)]:
        w = x + gain * noise
        w = w / np.maximum(1, np.max(np.abs(w), axis=1, keepdims=True))
        xx = np.concatenate([features(w[i : i + 64]) for i in range(0, len(w), 64)])
        z, _ = run((MODELS / (name + ".tflite")).read_bytes(), xx)
        out[key] = dict(
            n=len(w),
            top1=float((z[:, 1:].argmax(1) == labels).mean()),
            detected=float((z[:, 0] >= m["validation"]["threshold"]).mean()),
        )
    (RESULTS / "noise.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
