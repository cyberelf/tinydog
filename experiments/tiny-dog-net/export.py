"""Rebuild MLX weights as constant TF ops, fold batch norm and post-quantize."""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from common import CANDIDATES, load, quality, score, specs


def frozen(name, fold):
    w = dict(np.load(f"{name}{fold}.npz"))

    @tf.function(input_signature=[tf.TensorSpec([1, 49, 32, 1], tf.float32)])
    def call(x):
        for j, (op, _k, s, _c) in enumerate(specs(name)):

            def bn(key, layer=j):
                return w[f"norms.{layer}.{key}"]

            scale = bn("weight") / np.sqrt(bn("running_var") + 1e-5)
            weight = w[f"convs.{j}.weight"] * scale[:, None, None, None]
            bias = bn("bias") - scale * bn("running_mean")
            pad = "SAME" if s == 1 else "VALID"
            if op == "d":
                x = tf.nn.depthwise_conv2d(
                    x, tf.constant(weight.transpose(1, 2, 0, 3)), [1, s, s, 1], pad
                )
            else:
                x = tf.nn.conv2d(
                    x, tf.constant(weight.transpose(1, 2, 3, 0)), [1, s, s, 1], pad
                )
            x = tf.nn.relu(tf.nn.bias_add(x, tf.constant(bias)))
        x = tf.nn.avg_pool2d(x, ksize=(5, 1), strides=1, padding="VALID")
        x = tf.reshape(x, [1, -1])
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
        z.append(it.get_tensor(out["index"])[0])
    return (np.array(z, dtype="f") - zo) * so, dict(
        input=[si, zi], output=[so, zo], ops=ops
    )


def stats(n):
    c = 1
    h = 49
    w = 32
    params = macs = 0
    for op, k, s, out in specs(n):
        if s == 2:
            h = (h - k) // 2 + 1
            w = (w - k) // 2 + 1
        weights = k * k * out * (1 if op == "d" else c)
        params += weights + out
        macs += weights * h * w
        c = out
    assert (h, w) == (5, 3)
    return dict(parameters=params + 3 * c * 6 + 6, macs=macs + 3 * c * 6)


def export(n, fold, d):
    from train import Net, infer

    va = d["val"]
    tr = d["train"]
    samples = d["x"][np.random.default_rng(151).choice(tr, 256, replace=False)]
    fun = frozen(n, fold)
    m = Net(n)
    m.load_weights(f"{n}{fold}.npz")
    vf = infer(m, d["x"][va])
    chk = np.concatenate(
        [fun(tf.constant(row[None, ..., None])).numpy() for row in d["x"][va[:16]]]
    )
    error = float(np.max(np.abs(vf[:16] - chk)))
    assert error < 0.001, error
    model = convert(fun, samples)
    vq, info = run(model, d["x"][va])
    q = score(vq, d["b"][va], d["y"][va])
    f = score(vf, d["b"][va], d["y"][va])
    print(
        n,
        fold,
        len(model),
        f"val quant {quality(q):.4f} F1 {q['f1']:.4f} breed {q.get('top1', 0):.4f}",
        flush=True,
    )
    return model, dict(
        **stats(n),
        bytes=len(model),
        **info,
        fold_error=error,
        validation=q,
        float_validation=f,
    )


if __name__ == "__main__":
    fold = int(sys.argv[1])
    d = load(fold)
    summary = {}
    for n in sys.argv[2:] or CANDIDATES:
        model, item = export(n, fold, d)
        summary[n] = item
        Path(f"{n}{fold}.tflite").write_bytes(model)
    Path(f"val{fold}.json").write_text(json.dumps(summary, indent=2))
