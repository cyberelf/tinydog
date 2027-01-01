"""Export a single INT8 graph. The first five blocks run once per half second."""

import json
import sys

import numpy as np
import tensorflow as tf
from backbone import T, layers


def folded(head, layer, bn):
    alpha = head[bn + ".weight"] / np.sqrt(head[bn + ".running_var"] + 1.0e-4)
    return head[layer + ".weight"] * alpha[:, None], head[bn + ".bias"] - head[
        bn + ".running_mean"
    ] * alpha


def export(name):
    cfg = json.loads((T / f"{name}.json").read_text())
    tap = cfg["tap"]
    params = dict(np.load(T / f"{name}.npz"))
    w, b = folded(params, "project", "scale")
    raw = list(layers(tap))

    def cnn(a, low, high):
        for i, stride, dw, k, bias in raw:
            if not low <= i <= high:
                continue
            op = tf.nn.depthwise_conv2d if dw else tf.nn.conv2d
            a = op(a, tf.constant(k), [1, stride, stride, 1], "SAME")
            a = tf.nn.relu(tf.nn.bias_add(a, tf.constant(bias)))
        return a

    def tail(a):
        def pool(x):
            return tf.nn.avg_pool2d(x, [1, 4], [1, 4], "VALID")

        z = pool(cnn(a, 6, tap))
        z = tf.nn.conv2d(z, tf.constant(w.T[None, None]), 1, "VALID")
        return tf.nn.relu(tf.nn.bias_add(z, tf.constant(b)))

    @tf.function(
        input_signature=[
            tf.TensorSpec((1, 48, 64, 1), tf.float32, name="mel"),
            tf.TensorSpec((1, 6, 8, 256), tf.float32, name="previous"),
        ]
    )
    def graph(mel, previous):
        half = cnn(mel, 1, 5)
        return tail(tf.concat([previous, half], axis=1)), half

    rng = np.random.default_rng(2076)
    xx = (
        np.concatenate(
            [
                np.load(T / f"{p}.npy", mmap_mode="r")[
                    rng.choice(len(np.load(T / f"{p}.npy", mmap_mode="r")), 160, False)
                ]
                for p in ("room", "strong")
            ]
        ).astype("f")
        / 16
    )
    prev = cnn(tf.constant(xx[:, :48, :, None]), 1, 5).numpy()

    def representative():
        for i in rng.permutation(len(xx)):
            yield [xx[i : i + 1, 48:, :, None].copy(), prev[i : i + 1]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [graph.get_concrete_function()]
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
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
    print(name, len(buf), "bytes")
    print(
        [
            (v["index"], v["name"], tuple(v["shape"]), v["quantization"])
            for v in it.get_input_details() + it.get_output_details()
        ]
    )
    print([a["op_name"] for a in it._get_ops_details()])
    assert all(v["dtype"] in (np.int8, np.int32) for v in it.get_tensor_details())
    (T / f"{name}.tflite").write_bytes(buf)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        export(k)
