"""Do calibration on train only and select an INT8 detector before student test evaluation."""

import datetime
import json

import numpy as np
from int8 import package, run
from learn import ARCHS, ROOT, TRAIN, dev, multi_load, objective, reduce

from metrics import report


def main():
    train = multi_load(TRAIN)
    v, y = dev()
    models = {}
    for arch in ARCHS:
        for train_type in ("hard", "distilled"):
            key = arch + "_" + train_type
            path = ROOT / "models" / (key + ".npz")
            buf, m = package(path, arch, "level", "frame", train)
            (ROOT / "models" / (key + ".tflite")).write_bytes(buf)
            raw, _ = run(buf, v)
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
            models[key] = m
            print(
                key,
                m["bytes"],
                "score {:.5f} dev F1 {:.4f} {:.4f}".format(
                    score, m["valid"]["f1"], m["cal"]["f1"]
                ),
                flush=True,
            )
    # Smallest architecture within 0.007 of the best two-source ranking.
    best = max(m["criterion"] for m in models.values())
    eligible = [key for key, s in models.items() if s["criterion"] >= best - 0.007]
    winner = min(eligible, key=lambda k: (models[k]["bytes"], -models[k]["criterion"]))
    print("selected", winner, flush=True)
    with (ROOT / "index.json").open("x") as f:
        json.dump(
            {
                "selected": winner,
                "models": models,
                "created": datetime.datetime.now(datetime.UTC).isoformat(),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
