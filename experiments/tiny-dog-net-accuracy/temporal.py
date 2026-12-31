"""Optional half-second look-ahead. Only the development validation channels set its parameters."""

import json

import numpy as np
from audio_data import ROOT, R

PROFILES = {"accuracy": "model.json", "compact": "compact.json"}


def delayed(z, paths, alpha):
    t = 0.75 * z.max(1) + 0.25 * z.mean(1)
    past = np.roll(z[:, 2:].max(1), 1)
    future = np.roll(z[:, :3].max(1), -1)
    for u, shift in [(past, 1), (future, -1)]:
        boundary = paths != np.roll(paths, shift)
        u[boundary] = t[boundary]
    past[0] = t[0]
    future[-1] = t[-1]
    return (1 - alpha) * t + alpha * np.maximum(past, future)


def calibrate():
    from nets import binary

    d = np.load("detect.npz")
    valid = d["fold"] == 6
    y = d["y"][valid]
    paths = d["paths"][valid]
    configs = {}
    for k, f in PROFILES.items():
        spec = json.loads((ROOT / f).read_text())
        name = next(n for n, v in spec["models"].items() if v["kind"] == "frame")
        z = np.load("val_" + name + ".npy")
        options = []
        for weight in [0.0, 0.15, 0.3, 0.4, 0.5, 0.65]:
            s = delayed(z, paths, weight)
            th, m = binary(s, y)
            cut = float((s[s >= th].min() + s[s < th].max()) / 2.0)
            options.append(
                dict(
                    alpha=weight,
                    threshold=cut,
                    f1=float(m[0]),
                    precision=float(m[1]),
                    recall=float(m[2]),
                )
            )
        configs[k] = dict(
            selected=max(options, key=lambda v: v["f1"]), validation=options
        )
        print(k, configs[k]["selected"])
    (R / "temporal.json").write_text(json.dumps(configs, indent=2) + "\n")


if __name__ == "__main__":
    calibrate()
