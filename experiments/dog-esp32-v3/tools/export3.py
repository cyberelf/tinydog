"""Export one half-second encoder and cache the last three time bins. No teacher is embedded."""

import json
import sys

import numpy as np
import tensorflow as tf
from contrast import normalize
from infer90 import Network
from layout3 import layout, readout_bytes
from score90 import T, calibrate, load


def export(name):
    cfg = load(name)
    h = cfg["hidden"]
    assert cfg["future"] == 0 and cfg["hidden"] == cfg["widths"][-2]
    weights = dict(np.load(T / (name + ".npz")))

    def block(x, key, stride, pad):
        label = key + ".bn."
        g = weights[label + "weight"] / np.sqrt(weights[label + "running_var"] + 1e-4)
        w = weights[key + ".conv.weight"].transpose(1, 2, 3, 0) * g
        b = weights[label + "bias"] - weights[label + "running_mean"] * g
        return tf.nn.relu(
            tf.nn.bias_add(
                tf.nn.conv2d(x, tf.constant(w), [1, *stride, 1], pad), tf.constant(b)
            )
        )

    _, strides, tap, pool = layout(cfg["widths"])

    def encoder(x):
        for i, s in enumerate(strides):
            x = block(x, "blocks." + str(i), s, "SAME")
            if i == tap:
                short = tf.nn.avg_pool2d(x, pool, pool, "VALID")
        return block(tf.concat([short, x], axis=3), "mixer", (1, 1), "VALID")

    @tf.function(
        input_signature=[
            tf.TensorSpec((1, 48, 64, 2), tf.float32, name="mel"),
            tf.TensorSpec((1, 3, 1, h), tf.float32, name="previous"),
        ]
    )
    def graph(mel, previous):
        state = encoder(mel)
        return tf.concat([previous, state], axis=1), state

    rng = np.random.default_rng(2076)
    clips = []
    for part in ("room", "strong"):
        a = np.load(T / f"{part}.npy", mmap_mode="r")
        clips.append(a[rng.choice(len(a), 160, False)])
    x = normalize(np.concatenate(clips).reshape(-1, 2, 48, 64)).astype("f") / 16
    old = encoder(tf.constant(x[:, 0])).numpy()

    def samples():
        for i in rng.permutation(len(x)):
            yield [x[i : i + 1, 1].copy(), old[i : i + 1]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [graph.get_concrete_function()]
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = samples
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    buf = converter.convert()
    (T / f"{name}.tflite").write_bytes(buf)
    net = Network(name)
    it = net.it
    details = {t["index"]: t for t in it.get_tensor_details()}
    assert all(v["dtype"] in (np.int8, np.int32) for v in details.values())
    ops = it._get_ops_details()
    assert {r["op_name"] for r in ops} == {
        "CONV_2D",
        "AVERAGE_POOL_2D",
        "CONCATENATION",
    }
    macs = 0
    for r in ops:
        if r["op_name"] == "CONV_2D":
            f = details[r["inputs"][1]]["shape"]
            out = details[r["outputs"][0]]["shape"]
            macs += int(np.prod(f) * np.prod(out[1:3]))
    cfg.update(
        planes=2, cache_bytes=3 * h, conv_macs=macs, work_kib=48, persistent_kib=24
    )
    cfg["model_bytes"] = len(buf) + readout_bytes(h, cfg["widths"][-1], cfg["past"])
    print(name, len(buf), cfg["model_bytes"], macs, flush=True)
    (T / (name + ".json")).write_text(json.dumps(cfg, indent=2))
    (T / (name + "_io.json")).write_text(json.dumps(net.config, indent=2))
    for part in ["valid", "cal"]:
        net.run(part)
    calibrate(name)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        export(n)
