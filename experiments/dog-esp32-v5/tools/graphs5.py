"""Re-use the verified integer trunk and replace its final pointwise convolution."""

import hashlib
from copy import deepcopy

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from backbone import layers
from encode5 import T, trunk


def pack(m):
    b = flatbuffers.Builder(1 << 21)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def conv(m, op, w, b, scale):
    g = m.subgraphs[0]
    inp, kernel, bias = [g.tensors[i] for i in op.inputs]
    out = g.tensors[op.outputs[0]]
    assert tuple(kernel.shape) == w.shape and tuple(bias.shape) == b.shape
    axis = kernel.quantization.quantizedDimension
    peak = np.max(
        np.abs(w), axis=tuple(i for i in range(4) if i != axis), keepdims=True
    )
    weight = np.maximum(peak / 127, 1e-9).astype("f")
    per = weight.flatten() * inp.quantization.scale[0]
    assert (np.abs(b / per) < 2**31 - 1).all()
    kernel.quantization.scale = weight.flatten()
    m.buffers[kernel.buffer].data = (
        np.rint(w / weight).astype("i1").reshape(-1).view("u1")
    )
    bias.quantization.scale = per
    m.buffers[bias.buffer].data = np.rint(b / per).astype("<i4").reshape(-1).view("u1")
    out.quantization.scale = np.array([scale], "f")


def base(extra=False):
    m = schema.ModelT.InitFromPackedBuf(trunk("v1-accuracy").read_bytes())
    if extra:
        g = m.subgraphs[0]
        latest = 61
        pair = [(d, w, b) for i, _, d, w, b in layers(11) if i == 11]
        for i, (d, w, b) in enumerate(pair):
            op = deepcopy(g.operators[-4 + i])
            op.inputs[0] = latest
            for idx, j in ((op.inputs, 1), (op.inputs, 2), (op.outputs, 0)):
                u = deepcopy(g.tensors[idx[j]])
                u.name = b"yam11_" + str(len(g.tensors)).encode()
                m.buffers.append(deepcopy(m.buffers[u.buffer]))
                u.buffer = len(m.buffers) - 1
                idx[j] = len(g.tensors)
                g.tensors.append(u)
            latest = op.outputs[0]
            conv(m, op, w.transpose(3, 0, 1, 2), b, 0.085 if d else 0.055)
            if i == 0:
                added = [op]
            else:
                added.append(op)
        g.operators[-2].inputs = np.array([latest], dtype="i")
        g.tensors[62].quantization.scale = np.array([0.055], "f")
        g.operators[-2:-2] = added
        g.tensors[2].quantization.scale = g.tensors[3].quantization.scale * 0.055
    return m


def project(m, c):
    g = m.subgraphs[0]
    a = c["scale.weight"] / np.sqrt(c["scale.running_var"] + 1e-4)
    b = c["scale.bias"] - c["scale.running_mean"] * a
    w = c["project.weight"] * a[:, None] / (24 * g.tensors[62].quantization.scale[0])
    conv(m, g.operators[-1], w[:, None, None, :], b, 7.5 / 255)
    return pack(m)


def info(raw):
    it = Interpreter(
        model_content=raw,
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    x, state = it.get_input_details()
    y, cache = it.get_output_details()
    assert (
        tuple(y["shape"]) in ((1, 6, 1, 64), (1, 6, 1, 32))
        and y["quantization"][1] == -128
    )
    assert state["quantization"] == cache["quantization"]
    scale, zero = x["quantization"]
    table = (
        (
            np.rint(np.arange(-128, 128, dtype="f") / 16 / np.float32(scale)).astype(
                "i"
            )
            + zero
        )
        .clip(-128, 127)
        .astype("i1")
    )
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "table": table.tolist(),
        "input": x["quantization"],
        "state": state["quantization"],
        "output": y["quantization"],
    }


if __name__ == "__main__":
    (T / "deeper.tflite").write_bytes(pack(base(True)))
