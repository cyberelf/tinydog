"""Convert half-stream models, excluding every teacher and auxiliary readout."""

import json
import sys

import numpy as np
import tensorflow as tf
from backbone import T, layers
from export90 import folded


def convert(name):
    config = T / f"{name}.json"
    cfg = json.loads(config.read_text())
    k, mode = cfg["tap"], cfg["mode"]
    assert cfg["hidden"] == 64 and cfg["future"] == 0
    head = dict(np.load(T / (name + ".npz")))
    before = k in (7, 70) and mode in ("map", "linear")
    state_shape = (1, 3, 1, 64) if before else (1, 3, 4, 256 if k == 70 else 512)
    weights = list(layers(7 if k == 70 else k % 100))
    if k == 70:
        weights = weights[:-1]

    def stack(x, lo, hi):
        for i, stride, dw, w, b in weights:
            if lo <= i <= hi:
                call = tf.nn.depthwise_conv2d if dw else tf.nn.conv2d
                x = tf.nn.relu(
                    tf.nn.bias_add(
                        call(x, tf.constant(w), [1, stride, stride, 1], "SAME"),
                        tf.constant(b),
                    )
                )
        return x

    def project(x, label="project", bn="scale", width=1):
        w, b = folded(head, label, bn)
        w = w.T.reshape(1, width, -1, len(b))
        return tf.nn.relu(
            tf.nn.bias_add(tf.nn.conv2d(x, tf.constant(w), 1, "VALID"), tf.constant(b))
        )

    def pool(x):
        return tf.nn.avg_pool2d(x, [1, 4], [1, 4], "VALID")

    def classify(x):
        if mode == "linear":
            return project(pool(x))
        if mode in ("local", "band"):
            x = project(x, "local.squeeze", "local.bn")
            g = head["local.post.weight"] / np.sqrt(
                head["local.post.running_var"] + 1e-4
            )
            w = (
                (head["local.geom.weight"] * g[:, None, None, None])
                .transpose(1, 2, 0, 3)
                .copy()
            )
            b = head["local.post.bias"] - g * head["local.post.running_mean"]
            x = tf.nn.relu(
                tf.nn.bias_add(
                    tf.nn.depthwise_conv2d(x, tf.constant(w), [1, 1, 1, 1], "SAME"),
                    tf.constant(b),
                )
            )
            if mode == "band":
                return project(x, width=4)
        return pool(project(x))

    def first(mel):
        h = stack(mel, 1, 7)
        return classify(h) if before else h

    @tf.function(
        input_signature=[
            tf.TensorSpec((1, 48, 64, 1), tf.float32, name="mel"),
            tf.TensorSpec(state_shape, tf.float32, name="previous"),
        ]
    )
    def graph(mel, previous):
        state = first(mel)
        pair = tf.concat([previous, state], axis=1)
        if k > 100:
            assert k // 100 == 7 and mode == "linear"
            return project(
                tf.concat([pool(pair), pool(stack(pair, 8, k % 100))], axis=3)
            ), state
        return (pair if before else classify(stack(pair, 8, k))), state

    rng = np.random.default_rng(2076)
    clips = []
    for part in ["room", "strong"]:
        a = np.load(T / f"{part}.npy", mmap_mode="r")
        clips.append(a[rng.choice(len(a), 160, False)])
    x = np.concatenate(clips).astype("f")[..., None] / 16
    old = first(tf.constant(x[:, :48])).numpy()

    def samples():
        for i in rng.permutation(len(x)):
            yield [x[i : i + 1, 48:].copy(), old[i : i + 1]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [graph.get_concrete_function()]
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = samples
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    buf = converter.convert()
    it = tf.lite.Interpreter(
        model_content=buf,
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    details = {t["index"]: t for t in it.get_tensor_details()}
    assert all(v["dtype"] in (np.int8, np.int32) for v in details.values())
    ops = it._get_ops_details()
    names = {r["op_name"] for r in ops}
    assert names <= {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "AVERAGE_POOL_2D",
        "CONCATENATION",
    }, names
    a, b = it.get_input_details()
    c, d = it.get_output_details()
    assert (
        tuple(b["shape"]) == tuple(d["shape"]) == state_shape
        and b["quantization"] == d["quantization"]
    )
    assert tuple(c["shape"]) == (1, 6, 1, 64)
    macs = 0
    for r in ops:
        if "CONV_2D" in r["op_name"]:
            filt = details[r["inputs"][1]]["shape"]
            out = details[r["outputs"][0]]["shape"]
            macs += int(np.prod(filt) * np.prod(out[1:3]))
    cfg["cache_bytes"] = int(np.prod(state_shape))
    cfg["conv_macs"] = macs
    print(name, len(buf), cfg["cache_bytes"], macs, c["quantization"], flush=True)
    config.write_text(json.dumps(cfg, indent=2))
    (T / f"{name}.tflite").write_bytes(buf)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        convert(arg)
