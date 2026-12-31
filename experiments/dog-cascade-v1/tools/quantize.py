"""Fold batch normalization and export plain integer ESP-TFLite-Micro operators."""

import numpy as np
import tensorflow as tf
from nets import ARCH, geometry


def frozen(path, arch, kind):
    w = dict(np.load(path))
    h, fw, ch, *_ = geometry(arch)

    @tf.function(input_signature=[tf.TensorSpec([1, 49, 64, 1], tf.float32)])
    def call(x):
        for j, (_out, _k, s, p) in enumerate(ARCH[arch]):

            def bn(key, j=j):
                return w[f"norms.{j}.{key}"]

            scale = bn("weight") / np.sqrt(bn("running_var") + 1.0e-4)
            weight = w[f"layers.{j}.weight"] * scale[:, None, None, None]
            bias = bn("bias") - scale * bn("running_mean")
            x = tf.nn.conv2d(
                x,
                tf.constant(weight.transpose(1, 2, 3, 0)),
                [1, s, s, 1],
                "SAME" if p else "VALID",
            )
            x = tf.nn.relu(tf.nn.bias_add(x, tf.constant(bias)))
        if kind != "frame":
            x = tf.nn.avg_pool2d(x, ksize=(h, 1), strides=1, padding="VALID")
        x = tf.reshape(x, [-1, fw * ch])
        return tf.nn.bias_add(
            tf.matmul(x, tf.constant(w["head.weight"].T)), tf.constant(w["head.bias"])
        )

    return call.get_concrete_function()


def convert(fun, samples):
    conv = tf.lite.TFLiteConverter.from_concrete_functions([fun])
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([a[None, ..., None]] for a in samples)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def export():
    from audio4 import ROOT, digest, dump, loadjson
    from extract import features
    from inspect_model import runner
    from support import TRAIN, tflite

    rng = np.random.default_rng(993)
    x = np.vstack(
        [features(k, "int8")[rng.choice(len(features(k, "int8")), 80)] for k in TRAIN]
    )
    x = np.clip((x.astype("f") + 1) / 127.5, -1, 1).reshape(-1, 49, 64)
    x[0, 0, :2] = [-1, 1]
    data = convert(frozen(ROOT / "models/adapted.npz", "fast", "frame"), x)
    p = tflite("adapted")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    it, ins, outs = runner(p)
    meta = loadjson(ROOT / "models/networks.json")
    assert list(ins["quantization"]) == meta["accuracy"]["input"], ins["quantization"]
    assert not any(q["dtype"] == np.float32 for q in it.get_tensor_details())
    assert {a["op_name"] for a in it._get_ops_details()} <= {
        "CONV_2D",
        "FULLY_CONNECTED",
        "RESHAPE",
    }
    meta["adapted"] = {
        "input": ins["quantization"],
        "output": outs["quantization"],
        "sha256": digest(p),
        "bytes": len(data),
        "cut": 0.0,
    }
    dump(ROOT / "models/networks.json", meta)
    print(meta["adapted"])


if __name__ == "__main__":
    export()
