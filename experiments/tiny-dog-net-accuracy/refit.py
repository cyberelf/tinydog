"""After choosing on development data, refit and write two fixed deployment profiles."""

import hashlib
import json
from pathlib import Path

import numpy as np
from audio_data import ROOT
from breed import train
from choose import choose
from detect import reduce_scores
from int8 import package
from nets import binary


def write(name, models):
    m = next(r for r in models.values() if r["kind"] != "breed")
    z = reduce_scores(np.load("val_d_" + m["recipe"] + ".npy"))
    data = np.load("detect.npz")
    mask = data["fold"] == 6
    labels = data["y"][mask]
    v = m["threshold"]

    def midpoint(z, v):
        return float((z[z >= v].min() + z[z < v].max()) / 2)

    pos = z >= v
    cut = midpoint(z, v)
    assert np.array_equal(pos, z >= cut)
    prev = np.r_[z[0], z[:-1]]
    p = data["paths"][mask]
    prev[p != np.roll(p, 1)] = z[p != np.roll(p, 1)]
    history = 0.8 * z + 0.2 * prev
    val, _ = binary(history, labels)
    points = []
    for t in np.unique(z)[1:]:
        pred = z >= t
        tp = labels[pred].sum()
        points.append(
            [
                tp / pred.sum(),
                tp / labels.sum(),
                2 * tp / (pred.sum() + labels.sum()),
                float(t),
            ]
        )
    thresholds = {}
    for j, k in enumerate(["precision", "recall"]):
        opts = [u for u in points if u[j] >= 0.90]
        if opts:
            thresholds[k] = midpoint(z, max(opts, key=lambda q: q[2])[-1])
    profile = dict(
        models=models,
        threshold=cut,
        history_threshold=midpoint(history, val),
        alternate=thresholds,
        bytes=sum(v["bytes"] for v in models.values()),
        macs=sum(v["macs"] for v in models.values()),
    )
    print(name, profile["bytes"], profile["macs"], cut)
    (ROOT / name).write_text(json.dumps(profile, indent=2) + "\n")


def main():
    selection = choose()
    cache = {}
    for which, filename in [("accuracy", "model.json"), ("compact", "compact.json")]:
        config = selection[which]
        keys = config["breed"]["keys"]
        det = config["detector"]
        di = selection["detectors"][det]
        buf = Path("d_" + det + ".tflite").read_bytes()
        assert hashlib.sha256(buf).hexdigest() == di["sha256"]
        models = {"d_" + det: dict(di, weight=1.0, recipe=det)}
        (ROOT / "models" / ("d_" + det + ".tflite")).write_bytes(buf)
        for key in keys:
            if key not in cache:
                fname = "b_" + key
                train(key, -1, 2943, fname + ".npz")
                arch, mode, level, volume = key.split("-")
                samples = []
                for n in ["breed", "extra"] if volume == "more" else ["breed"]:
                    d = np.load(n + ".npz")
                    samples.append(d["x"][d["fold"] >= 0])
                model, info = package(
                    fname + ".npz", arch, mode, "breed", np.concatenate(samples)
                )
                (ROOT / "models" / (fname + ".tflite")).write_bytes(model)
                cache[key] = info
            models["b_" + key] = dict(cache[key], weight=1.0 / len(keys), recipe=key)
        write(filename, models)


if __name__ == "__main__":
    main()
