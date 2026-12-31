"""Follow-up experiment using within-window normalization. This is exploratory on already-scored sets."""

import json
import sys

import numpy as np
from learn import ROOT, TRAIN, fit, load, multi_load, objective, reduce, transform

from metrics import report


def train():
    d = np.load(ROOT / "results/teacher_train.npz")
    groups = {k: np.where(d["split"] == k)[0] for k in TRAIN}
    z = np.clip(3.5 * (d["score"] - float(d["cutoff"])), -7, 7).astype("f")
    x = multi_load(TRAIN)
    v = multi_load(["valid", "cal"])
    y = [load("valid", "time").max(1), load("cal", "tags")[:, 0].max(1)]
    for mode in ["mel", "edge"]:
        for kd in [True, False]:
            fit(
                "fast",
                kd,
                groups,
                transform(x, mode),
                d["time"],
                z,
                transform(v, mode),
                y,
                prefix=mode + "_",
            )


def export():
    from datetime import UTC, datetime

    from int8 import package, run

    x = multi_load(TRAIN)
    v = multi_load(["valid", "cal"])
    y = [load("valid", "time").max(1), load("cal", "tags")[:, 0].max(1)]
    original = json.loads((ROOT / "index.json").read_text())
    data = {k: m for k, m in original["models"].items() if k.startswith("fast_")}
    for mode in ["mel", "edge"]:
        for kind in ("hard", "distilled"):
            key = mode + "_fast_" + kind
            buf, m = package(ROOT / "models" / (key + ".npz"), "fast", mode, "frame", x)
            (ROOT / "models" / (key + ".tflite")).write_bytes(buf)
            raw, _ = run(buf, transform(v, mode))
            scores = reduce(raw)
            score, a, b = objective(scores, y)
            t = a["threshold"]
            first, second = np.split(scores, [len(y[0])])
            m.update(
                threshold=t,
                valid=report(first, y[0], t),
                cal=report(second, y[1], t),
                valid_ap=a["ap"],
                cal_ap=b["ap"],
                criterion=score,
            )
            data[key] = m
    for name, m in data.items():
        m["followup"] = (
            0.50 * m["valid"]["f1"] + 0.35 * m["cal"]["f1"] + 0.15 * m["cal_ap"]
        )
        print(name, m["valid"]["f1"], m["cal"]["f1"], m["followup"], flush=True)
    chosen = max(data, key=lambda k: data[k]["followup"])
    print("selected", chosen, flush=True)
    with (ROOT / "levels.json").open("x") as f:
        json.dump(
            {
                "selected": chosen,
                "models": data,
                "created": datetime.now(UTC).isoformat(),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    else:
        train()
