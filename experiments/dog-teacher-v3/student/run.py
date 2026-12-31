"""Desk test for a published one-second INT8 student. No teacher or BLAS training framework needed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from audio_data import feat, transform
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent


def inference(file, profile="default"):
    import tensorflow as tf

    models = json.loads((ROOT / "index.json").read_text())["models"]
    follow = json.loads((ROOT / "levels.json").read_text())
    models.update(follow["models"])
    key = follow["selected"] if profile == "default" else profile
    meta = models[key]
    buf = (ROOT / "models" / (key + ".tflite")).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == meta["sha256"]
    it = tf.lite.Interpreter(
        model_content=buf,
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]
    x, sr = sf.read(file, dtype="float32", always_2d=True)
    x = x.mean(1)
    if not len(x):
        raise ValueError("Empty input")
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    if len(x) < 16000:
        x = np.pad(x, (0, 16000 - len(x)))
    for i in range(0, len(x) - 15999, 8000):
        a = transform(feat(x[None, i : i + 16000]), meta["mode"])
        it.set_tensor(
            inp["index"],
            np.clip(np.rint(a / si) + zi, -128, 127).astype("int8")[..., None],
        )
        it.invoke()
        v = (it.get_tensor(out["index"]).astype("f") - zo) * so
        z = 0.75 * v.max() + 0.25 * v.mean()
        yield i / 16000, float(z), int(z >= meta["threshold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="default")
    o = parser.parse_args()
    print("start_s,score,dog")
    for t, z, y in inference(o.audio, o.model):
        print(f"{t:.2f},{z:.8f},{y}")
