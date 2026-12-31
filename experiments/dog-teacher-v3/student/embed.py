"""Extract quantized coefficients, biases and fixed-point scales from the selected INT8 flatbuffer."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from nets import ARCH

ROOT = Path(__file__).resolve().parent


def flat():
    cfg = json.loads((ROOT / "levels.json").read_text())
    key = cfg["selected"]
    info = cfg["models"][key]
    buf = (ROOT / "models" / (key + ".tflite")).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == info["sha256"]
    t = tf.lite.Interpreter(
        model_content=buf,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    t.allocate_tensors()
    return key, info, t


def generate():
    key, meta, t = flat()
    q = {v["index"]: v for v in t.get_tensor_details()}
    cpp = [
        "#pragma once",
        "#include <cstdint>",
        "// Generated from " + key + ".tflite by embed.py",
        "namespace tiny_dog {",
        "struct Layer {int ih,iw,ic,oh,ow,oc,kh,kw,stride,pad,iz,oz,low; const int8_t *w; const int32_t *bias,*mult,*rshift;};",
    ]

    def arr(dtype, name, v):
        vals = list(map(str, map(int, np.ravel(v))))
        data = ",\n".join(",".join(vals[i : i + 28]) for i in range(0, len(vals), 28))
        cpp.append(
            "alignas(4) static constexpr "
            + dtype
            + " "
            + name
            + "[] = {\n"
            + data
            + "};"
        )

    layers = []
    sizes = [49 * 64, 0]
    for op in t._get_ops_details():
        if op["op_name"] == "RESHAPE":
            continue
        n = len(layers)
        a, w, b = op["inputs"]
        o = op["outputs"][0]
        si, iz = q[a]["quantization"]
        so, oz = q[o]["quantization"]
        scales = q[w]["quantization_parameters"]["scales"]
        assert np.all(q[w]["quantization_parameters"]["zero_points"] == 0)
        if op["op_name"] == "CONV_2D":
            _, ih, iw, ic = map(int, q[a]["shape"])
            _, oh, ow, oc = map(int, q[o]["shape"])
            _, kh, kw, _ = map(int, q[w]["shape"])
            out, k, s, p = ARCH[meta["arch"]][n]
            assert kh == kw == k and out == oc and oz == -128
        else:
            assert op["op_name"] == "FULLY_CONNECTED"
            ih, ic = map(int, q[a]["shape"])
            oh, oc = map(int, q[o]["shape"])
            iw = ow = kh = kw = s = 1
            p = 0
        assert len(scales) == oc
        mult = []
        rshift = []
        for v in scales:
            f, e = math.frexp(si * float(v) / so)
            m = round(f * (2**31))
            if m == 2**31:
                m //= 2
                e += 1
            assert -30 <= e <= 0
            mult.append(m)
            rshift.append(-e)
        sizes[(n + 1) % 2] = max(sizes[(n + 1) % 2], oh * ow * oc)
        arr("int8_t", f"w{n}", t.get_tensor(w))
        arr("int32_t", f"b{n}", t.get_tensor(b))
        arr("int32_t", f"m{n}", mult)
        arr("int32_t", f"s{n}", rshift)
        layers.append(
            "{"
            + ",".join(
                map(
                    str,
                    [
                        ih,
                        iw,
                        ic,
                        oh,
                        ow,
                        oc,
                        kh,
                        kw,
                        s,
                        p,
                        iz,
                        oz,
                        -128,
                        f"w{n}",
                        f"b{n}",
                        f"m{n}",
                        f"s{n}",
                    ],
                )
            )
            + "}"
        )
    cpp.append("static constexpr Layer layers[]={\n" + ",\n".join(layers) + "};")
    cpp.append(
        f"constexpr int kEven={sizes[0]},kOdd={sizes[1]},kFrames={oh},kInZero={meta['input'][1]},kOutZero={oz};"
    )
    cpp.append(
        f"constexpr float kInScale={meta['input'][0]}f,kOutScale={so}f,kCut={meta['threshold']}f;"
    )
    cpp.append(
        "constexpr int kMode="
        + str({"level": 0, "mel": 2, "edge": 4}[meta["mode"]])
        + ";"
    )
    cpp.append("}")
    (ROOT / "esp32/coefficients.hpp").write_text("\n".join(cpp) + "\n")


if __name__ == "__main__":
    generate()
