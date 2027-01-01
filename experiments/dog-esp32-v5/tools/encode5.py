"""Causal INT8 training features and reference kernels for the five final graphs."""

import argparse
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

P = Path(os.environ["P"])
T = Path(os.environ["T"])


def trunk(name):
    v, key = name.split("-")
    model = P.parent / f"dog-esp32-{v}" / "profiles" / key / "dog.tflite"
    ref = json.loads(
        (P / "experiments" / f"dog-esp32-{v}" / "results/frozen.json").read_text()
    )["models"][key]
    assert (
        hashlib.sha256(model.read_bytes()).hexdigest()
        == ref["sha256"][ref["name"] + ".tflite"]
    )
    return model


def infer_range(name, part, final, lo=0, hi=None):
    path = (
        T / "deeper.tflite"
        if name == "deeper"
        else ((T / f"{name}.tflite") if final else trunk(name))
    )
    mid = name in ("deeper", "v1-accuracy")
    it = Interpreter(
        model_path=str(path),
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF
        if final
        else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        experimental_preserve_all_tensors=mid,
    )
    it.allocate_tensors()
    x, old = it.get_input_details()
    y, new = it.get_output_details()
    assert new["quantization"] == old["quantization"] and y["quantization"][1] == -128
    if mid:
        a = next(r for r in it.get_tensor_details() if r["index"] == 62)
        assert a["quantization"][1] == -128 and tuple(a["shape"]) == (1, 6, 1, 512)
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
    d = np.load(
        T / (part + ("_layout.npz" if part in ("test", "fresh") else "_labels.npz"))
    )
    ids = d["ids"][lo:hi]
    samples = np.load(T / f"{part}.npy", mmap_mode="r")[lo:hi]
    assert len(ids) == len(samples)
    width = int(y["shape"][-1])
    planes = int(x["shape"][-1])
    outs = np.empty((len(ids), 6, width), "i1")
    if mid:
        hidden = np.empty((len(ids), 6, 512), "i1")
    empty = np.full(old["shape"], old["quantization"][1], "i1")
    start = time.time()
    for j in range(len(ids)):
        if j % 512 == 0:
            from contrast import normalize

            chunk = samples[j : j + 512].reshape(-1, 48, 64)
            if planes == 2:
                chunk = normalize(chunk)
            batch = table[chunk.astype("i2") + 128].reshape(-1, 2, 1, 48, 64, planes)
        first = not j or ids[j] != ids[j - 1]
        if first:
            prev = empty
        for k in [0, 1] if first else [1]:
            it.set_tensor(old["index"], prev)
            it.set_tensor(x["index"], batch[j % 512, k])
            it.invoke()
            prev = it.get_tensor(new["index"])
        outs[j] = it.get_tensor(y["index"]).reshape(6, width)
        if mid:
            hidden[j] = it.get_tensor(62).reshape(6, 512)
    if mid:
        np.save(T / f"{'layer11' if name == 'deeper' else 'trunk'}_{part}.npy", hidden)
    if final:
        return outs
    np.save(T / f"{name}_{part}.npy", outs)
    print(name, part, len(ids), round(time.time() - start, 3), flush=True)


def extract(name, part, final=False):
    if not final:
        return infer_range(name, part, False)
    start = time.time()
    size = len(np.load(T / f"{part}.npy", mmap_mode="r"))
    # Only one half of acoustic state is carried. Warm every worker with
    # the first half of its first window and restore chronological order.
    workers = 8
    limits = np.linspace(0, size, workers + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [
            pool.submit(infer_range, name, part, True, i, j)
            for i, j in itertools.pairwise(limits)
        ]
    outs = np.concatenate([r.result() for r in tasks])
    assert len(outs) == size
    np.savez(
        T / f"{name}_{part}_emb.npz",
        emb=outs,
        sha=hashlib.sha256((T / f"{name}.tflite").read_bytes()).hexdigest(),
    )
    print(name, part, size, round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("parts", nargs="+")
    args = p.parse_args()
    for part in args.parts:
        extract(args.name, part)
