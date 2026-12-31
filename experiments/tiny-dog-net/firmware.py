"""Embed the selected model and a deterministic input/output smoke test."""

import hashlib

import numpy as np
from common import ROOT
from export import run
from prepare import features
from verify_frontend import stimulus, test


def stage(model, threshold):
    folder = ROOT / "esp32" / "main"
    x = features(stimulus()[None, :].astype("f") / 32768)
    values, info = run(model, x)
    check = test(*info["input"])
    scale, zero = info["output"]
    expected = np.rint(values[0] / scale + zero).astype(int)
    (folder / "dog.tflite").write_bytes(model)
    (folder / "model_config.hpp").write_text(
        "#pragma once\nconstexpr float kThreshold = %.8ff;\n" % threshold
        + "constexpr int kExpected[6] = {"
        + ", ".join(map(str, expected))
        + "};\n"
    )
    rec = dict(
        **check, expected=expected.tolist(), sha256=hashlib.sha256(model).hexdigest()
    )
    print(rec)
    return rec
