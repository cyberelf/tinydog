"""Measure convolution multiplies per hop on exported V1 and V2 graphs."""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def graph_cost(path):
    it = tf.lite.Interpreter(
        model_path=str(path),
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    details = {t["index"]: t for t in it.get_tensor_details()}
    macs = 0
    for r in it._get_ops_details():
        if r["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            filt = details[r["inputs"][1]]["shape"]
            out = details[r["outputs"][0]]["shape"]
            macs += int(np.prod(filt) * np.prod(out[1:3]))
    state = it.get_input_details()[1]
    assert state["dtype"] == np.int8
    return {"conv_macs": macs, "cache_bytes": int(np.prod(state["shape"]))}


if __name__ == "__main__":
    versions = {}
    for v, folder in zip(["v1", "v2"], sys.argv[1:], strict=True):
        versions[v] = {
            key: graph_cost(Path(folder) / "profiles" / key / "dog.tflite")
            for key in ("accuracy", "compact", "voice", "home")
        }
    print(json.dumps(versions, indent=2))
