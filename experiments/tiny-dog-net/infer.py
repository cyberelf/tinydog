"""Run the shipped INT8 model locally on a WAV. No fitted state is needed."""

import json
import sys

import numpy as np
import soundfile as sf
from common import MODELS, RESULTS
from export import run
from prepare import BREEDS, features
from scipy.signal import resample_poly


def predict(path):
    name = json.loads((RESULTS / "selection.json").read_text())["chosen"]
    th = json.loads((RESULTS / "metrics.json").read_text())[name]["validation"][
        "threshold"
    ]
    x, s = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if not len(x):
        raise ValueError("empty audio")
    if s != 16000:
        x = resample_poly(x, 16000, s)
    x = np.pad(x, (0, max(0, 16000 - len(x))))
    starts = list(range(0, len(x) - 15999, 4000))
    if starts[-1] + 16000 < len(x):
        starts.append(len(x) - 16000)
    model = (MODELS / (name + ".tflite")).read_bytes()
    for i in range(0, len(starts), 128):
        chunk = starts[i : i + 128]
        samples = np.stack([x[t : t + 16000] for t in chunk])
        z, _ = run(model, features(samples))
        for st, v in zip(chunk, z, strict=True):
            label = BREEDS[v[1:].argmax()] if v[0] >= th else "none"
            print(
                f"{st / 16000:8.3f}s  logit={v[0]:+6.3f}  threshold={th:+.2f}  {label}"
            )


if __name__ == "__main__":
    predict(sys.argv[1])
