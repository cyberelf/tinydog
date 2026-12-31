"""A common waveform-only model and one operating point for both label conventions."""

import numpy as np
from cache11 import CACHE
from catboost import CatBoostClassifier
from learning import DEV, ROOT, fit, report, save, training_truth


def predict(cfg, part):
    x = np.column_stack(
        [np.load(CACHE / part / (c + ".npy")) for c in cfg["cfg"]["cols"]]
    )
    return np.mean(
        [
            CatBoostClassifier()
            .load_model(str(ROOT / "models" / h["file"]))
            .predict(x, prediction_type="RawFormulaVal", thread_count=2)
            for h in cfg["heads"]
        ],
        0,
    )


def shared_threshold(z, y):
    from gate11 import gridscore, smooth

    grid = 0.04 * np.arange(-100, 101)
    scores = [smooth(gridscore(v, t, grid)) for v, t in zip(z, y, strict=True)]
    a, b = scores
    pos = np.argmax(0.6 * np.minimum(a, b) + 0.2 * (a + b))
    return float(grid[pos + 3])


def run(cfg):
    result = fit(cfg)
    z = [np.load(CACHE / "cal" / (cfg["name"] + ".npy")), predict(result, "valid")]
    np.save(CACHE / "valid" / (cfg["name"] + ".npy"), z[1])
    y = [training_truth(p) for p in DEV]
    threshold = shared_threshold(z, y)
    m = {p: report(a, b >= threshold) for p, a, b in zip(DEV, y, z, strict=True)}
    print("shared", cfg["name"], threshold, m, flush=True)
    save(
        dict(shared=threshold, validation=m),
        ROOT / "results" / (cfg["name"] + "_operating.json"),
    )


if __name__ == "__main__":
    run(
        dict(
            name="unified",
            parts=["room", "strong"],
            dev="cal",
            cols=["basic", "compact", "additional"],
            mode="broad",
        )
    )
    run(
        dict(
            name="unified_extra",
            parts=["room", "strong", "extra"],
            dev="cal",
            cols=["basic", "compact"],
            mode="full",
        )
    )
