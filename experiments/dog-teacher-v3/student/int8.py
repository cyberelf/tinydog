"""Fold batch normalization and export plain integer ESP-TFLite-Micro operators."""

import hashlib

import numpy as np
import tensorflow as tf
from audio_data import transform
from nets import ARCH, CNN, geometry, infer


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


def run(model, x):
    it = tf.lite.Interpreter(
        model_content=model,
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    assert inp["dtype"] == out["dtype"] == np.int8
    assert not any(t["dtype"] == np.float32 for t in it.get_tensor_details())
    si, zi = inp["quantization"]
    so, zo = out["quantization"]
    ops = [q["op_name"] for q in it._get_ops_details()]
    assert set(ops) <= {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "AVERAGE_POOL_2D",
        "RESHAPE",
        "FULLY_CONNECTED",
    }, ops
    q = np.clip(np.rint(x / si) + zi, -128, 127).astype("int8")
    z = []
    for a in q:
        it.set_tensor(inp["index"], a[None, ..., None])
        it.invoke()
        z.append(it.get_tensor(out["index"]).ravel())
    return (np.array(z, dtype="f").reshape(len(z), -1) - zo) * so, {
        "input": [si, zi],
        "output": [so, zo],
        "ops": ops,
    }


def package(path, arch, mode, kind, training):
    samples = transform(
        training[np.random.default_rng(777).choice(len(training), 256, replace=False)],
        mode,
    )
    fun = frozen(path, arch, kind)
    m = CNN(arch, 5 if kind == "breed" else 1, kind)
    m.load_weights(str(path))
    t = np.concatenate(
        [
            fun(tf.constant(row[None, ..., None])).numpy().reshape(1, -1)
            for row in samples[:20]
        ]
    )
    error = float(np.max(np.abs(t - infer(m, samples[:20]))))
    assert error < 1e-3, error
    buf = convert(fun, samples)
    _, info = run(buf, samples[:2])
    h, w, c, weights, macs = geometry(arch)
    out = 5 if kind == "breed" else 1
    info.update(
        bytes=len(buf),
        sha256=hashlib.sha256(buf).hexdigest(),
        arch=arch,
        mode=mode,
        kind=kind,
        error=error,
        parameters=weights + (w * c + 1) * out,
        macs=macs + w * c * out * (h if kind == "frame" else 1),
    )
    return buf, info
