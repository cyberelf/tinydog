"""Offline teacher. All operating points come from the locked file, never from the input."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

import dense
import train
from blind import signal, windows
from conv import Teacher, aggregate, infer, predict
from data import ROOT, frontend, load
from prior import Head, index_neighbours, names, normalize

REFERENCE = ROOT / "reference"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def config():
    cfg = json.loads((ROOT / "lock.json").read_text())
    for name, saved in cfg["hashes"].items():
        if digest(ROOT / name) != saved:
            raise ValueError("wrong file: " + name)
    return cfg


def get_net(name):
    d = train.M
    if name in dense.RUNS:
        m = dense.net(name)
    elif name in train.RUNS:
        m = train.get(name)
    else:
        d = REFERENCE
        if name == "conv720":
            m = Teacher()
        elif name in ("beats1", "beats2"):
            m = Head(context=(name == "beats2"))
        else:
            raise ValueError(name)
    m.load_weights(str(d / (name + ".safetensors")))
    m.eval()
    return m


def combine(weights, scores):
    return sum(scores[name] * w for name, w in weights.items())


def cached(split):
    if split in ("desed", "clips"):
        p = load(split, "paths")
    else:
        p = names(split)
    return (
        load(split, "pcm"),
        p,
        {
            k: load(split, k)
            for k in ["beats", "mel", "long", "quarter"]
            if Path(split + "_" + k + ".npy").exists()
        },
    )


def raw(nets, w, p, features=None):
    if features is None:
        features = {}
    index = index_neighbours(p)
    assert len(w) == len(index) > 0
    result = {}
    if "conv720" in nets:
        net = nets["conv720"]
        if "mel" in features:
            out = predict(net, features["mel"])
        else:
            out = np.concatenate(
                [predict(net, frontend(w[j : j + 96])) for j in range(0, len(w), 96)]
            )
        result["conv720"] = aggregate(out)
    needlong = {k for k in nets if k in train.RUNS and train.RUNS[k][0] == "long"}
    needshort = set(nets) - needlong - {"conv720"}
    needquarter = needshort.intersection(dense.RUNS)
    if (needshort and "beats" not in features) or (
        needquarter and "quarter" not in features
    ):
        from beats import Encoder
        from fbank import batch

        encoder = Encoder()
        if "beats" not in features:
            features["beats"] = np.concatenate(
                [
                    np.asarray(
                        encoder(mx.array(batch(w[j : j + 64])[:, :96].numpy()))
                    ).astype("float16")
                    for j in range(0, len(w), 64)
                ]
            )
        if needquarter and "quarter" not in features:
            from quarter import compute

            features["quarter"] = compute(encoder, w, index)
        del encoder
    if needlong and "long" not in features:
        from beats import Encoder
        from longview import encode

        m = Encoder(long=True)
        features["long"] = np.concatenate(
            [encode(m, w, index[j : j + 48]) for j in range(0, len(w), 48)]
        )
        del m
    if needshort:
        with np.load(train.M / "beats.npz") as stats:
            mu, scale = stats["mean"], stats["scale"]
        short = normalize(features["beats"], mu, scale)
        pad = np.concatenate([short, np.zeros_like(short[:1])])
        if needquarter:
            both = dense.pair(features["beats"], features["quarter"], mu, scale)
            mapping = dense.grid(p)[::2]
        for key in sorted(needshort):
            if key in needquarter:
                x, ix = both, mapping
            elif key == "beats2" or (
                key in train.RUNS and train.RUNS[key][0] == "aligned"
            ):
                x, ix = pad, index
            else:
                x, ix = short, index[:, 1]
            result[key] = aggregate(
                np.concatenate(
                    [infer(nets[key], x[ix[j : j + 96]]) for j in range(0, len(w), 96)]
                )
            )
    if needlong:
        with np.load(train.M / "long.npz") as stats:
            z = normalize(features["long"], stats["mean"], stats["scale"])
        for key in sorted(needlong):
            result[key] = aggregate(infer(nets[key], z))
    assert all(len(v) == len(w) and np.isfinite(v).all() for v in result.values())
    return result


def offline(a, mode="context", operating="recall90"):
    if not len(a):
        raise ValueError("Empty file")
    cfg = config()[mode]
    nets = {key: get_net(key) for key in cfg["weights"]}
    # Process long recordings in blocks with a one-window halo on each side.
    starts = np.arange(0, max(1, len(a) - 15999), 8000)
    for i in range(0, len(starts), 256):
        j = min(i + 256, len(starts))
        lo = max(0, i - 1)
        hi = min(j + 1, len(starts))
        b = a[starts[lo] : starts[hi - 1] + 16000]
        w = np.stack([x for _, x in windows(b)])
        assert len(w) == hi - lo
        out = combine(cfg["weights"], raw(nets, w, np.zeros(len(w), int)))
        for k in range(i, j):
            z = float(out[k - lo])
            yield float(starts[k] / 16000), z, int(z >= cfg["thresholds"][operating])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--mode", choices=["context", "single"], default="context")
    parser.add_argument(
        "--operating-point", choices=["recall90", "quiet"], default="recall90"
    )
    opt = parser.parse_args()
    print("start_s,score,dog")
    for t, z, y in offline(signal(opt.audio), opt.mode, opt.operating_point):
        print(f"{t:.2f},{z:.8f},{y}")
