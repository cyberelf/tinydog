import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from audio4 import ROOT, digest, dump
from support import MODES, tflite


def runner(path):
    it = tf.lite.Interpreter(
        model_path=str(path),
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    x = it.get_input_details()[0]
    y = it.get_output_details()[0]
    assert x["dtype"] == y["dtype"] == np.int8
    assert np.prod(x["shape"]) == 49 * 64 and np.prod(y["shape"]) == 5
    return it, x, y


if __name__ == "__main__":
    models = {}
    for mode, cut in zip(MODES[:2], (-0.9477189183, -0.8942916989)):
        p = tflite(mode)
        it, x, y = runner(p)
        models[mode] = {
            "input": x["quantization"],
            "output": y["quantization"],
            "sha256": digest(p),
            "bytes": p.stat().st_size,
            "cut": cut,
        }
        assert np.array_equal(x["shape"], [1, 49, 64, 1])
    assert models["accuracy"]["input"] == models["compact"]["input"]
    print(models)
    dump(ROOT / "models/networks.json", models)
