"""TensorFlow reference used to validate the local MixIT adapter. No audio files required."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
import tensorflow.compat.v1 as tf
from assets27 import CKPT, STORE, verify

INPUT = "input_audio/receiver_audio:0"
OUTPUT = "denoised_waveforms:0"
tf.disable_eager_execution()


def inspect(folder):
    folder.mkdir(exist_ok=True, parents=True)
    variables = tf.train.list_variables(str(STORE / CKPT))
    (folder / "vars.json").write_text(json.dumps(variables, indent=2))
    g = tf.MetaGraphDef.FromString((STORE / "inference.meta").read_bytes())
    ops = {v.name: v for v in g.graph_def.node}
    need = set()

    def add(k):
        key = k.lstrip("^").split(":")[0]
        if key in need:
            return
        need.add(key)
        for j in ops[key].input:
            add(j)

    import sys

    sys.setrecursionlimit(24000)
    add(OUTPUT)
    wanted = [v for v in g.graph_def.node if v.name in need]
    print(
        "nodes",
        len(ops),
        len(wanted),
        len(variables),
        Counter(v.op for v in wanted),
        flush=True,
    )

    def line(v):
        attrs = {}
        for k in [
            "strides",
            "padding",
            "dilations",
            "epsilon",
            "ksize",
            "data_format",
            "axis",
        ]:
            if k in v.attr:
                attrs[k] = str(v.attr[k]).replace("\n", " ")
        if v.op == "Const":
            a = tf.make_ndarray(v.attr["value"].tensor)
            if a.size < 18:
                attrs["c"] = str(a.tolist())
        return " ".join([v.name, v.op, ",".join(v.input), str(attrs)])

    (folder / "graph.txt").write_text("\n".join(line(v) for v in wanted))
    (folder / "allops.json").write_text(
        json.dumps(dict(Counter(v.op for v in g.graph_def.node)))
    )
    names = [k for k, _ in variables if k in need or k + "/read" in need]
    print("weights", len(names), flush=True)
    reader = tf.train.load_checkpoint(str(STORE / CKPT))
    np.savez(folder / "weights.npz", **{k: reader.get_tensor(k) for k in names})


def run(folder):
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.train.import_meta_graph(
            str(STORE / "inference.meta"), clear_devices=True
        )
    a, b = [graph.get_tensor_by_name(k) for k in (INPUT, OUTPUT)]
    print(a, b, flush=True)
    with tf.Session(graph=graph) as session:
        saver.restore(session, str(STORE / CKPT))
        rng = np.random.default_rng(2707)
        for n in [16000, 35563, 160000]:
            t = np.arange(n) / 16000.0
            q = rng.standard_normal(n) * 0.016 + 0.08 * np.sin(
                2 * np.pi * (240 * t + 70 * t * t)
            ) * np.maximum(0, np.sin(21 * t))
            x = q.astype("f")[None, None, :]
            start = time.perf_counter()
            y = session.run(b, feed_dict={a: x})
            print(
                "time",
                round(time.perf_counter() - start, 3),
                x.shape,
                y.shape,
                float(abs(x - y.sum(-2, keepdims=True)).max()),
                flush=True,
            )
            np.savez(folder / ("ref" + str(n) + ".npz"), x=x, y=y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["inspect", "test"])
    ap.add_argument("--output", type=Path, default=Path("reference27"))
    a = ap.parse_args()
    verify()
    if a.action == "inspect":
        inspect(a.output)
    else:
        run(a.output)
