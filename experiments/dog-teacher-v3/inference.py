"""V3 offline inference. One strict second, a two-second context, or a five-second experimental view."""

import argparse
import json
from pathlib import Path

import numpy as np

import tag_head
import v2_inference as base
from blind import signal, windows
from data import ROOT, load
from prior import index_neighbours
from third import RUNS, model, padded, paths, run, transform
from v2_inference import combine, digest


def config():
    cfg = json.loads((ROOT / "selection.json").read_text())
    for p, h in cfg["hashes"].items():
        if digest(ROOT / p) != h:
            raise ValueError("Changed model artifact: " + p)
    return cfg


class Pipeline:
    def __init__(self, keys):
        self.prev = base.config()
        self.old = [m for m in ("context", "single") if "v2_" + m in keys]
        self.nets = {k: model(k) for k in keys if k in RUNS}
        self.tags = [k for k in keys if k in tag_head.RUNS]
        old_keys = sorted({k for m in self.old for k in self.prev[m]["weights"]})
        self.v2 = {k: base.get_net(k) for k in old_keys}
        self.be = None

    def scores(self, w, p, features=None):
        f = {} if features is None else features
        if "beats" not in f:
            from beats import Encoder
            from embed3 import short

            if self.be is None:
                self.be = Encoder()
            f["beats"] = np.concatenate(
                [short(self.be, w[i : i + 64]) for i in range(0, len(w), 64)]
            )
        results = {}
        if self.v2:
            prior = base.raw(self.v2, w, p, f)
            for mode in self.old:
                results["v2_" + mode] = combine(self.prev[mode]["weights"], prior)
        if self.nets:
            x = padded(transform(f["beats"]))
            grid = index_neighbours(p)
            for k, m in self.nets.items():
                results[k] = run(m, x, grid[:, 1] if m.mode == "single" else grid)[:, 0]
        results.update(tag_head.score(self.tags, f["beats"], p))
        return results


def cached(split, keys):
    pipe = Pipeline(keys)
    p = paths(split)
    fields = ["pcm", "beats"]
    if "v2_context" in keys:
        fields.extend(["long", "quarter"])
    rows = {k: load(split, k) for k in fields}
    out = {k: [] for k in keys}
    for start in range(0, len(p), 2048):
        i = max(0, start - 4)
        end = min(start + 2048, len(p))
        j = min(end + 4, len(p))
        f = {k: v[i:j] for k, v in rows.items()}
        result = pipe.scores(f.pop("pcm"), p[i:j], f)
        for k in keys:
            out[k].append(result[k][start - i : end - i])
    return {k: np.concatenate(v) for k, v in out.items()}


def offline(a, mode="context"):
    if not len(a):
        raise ValueError("Empty audio")
    item = config()[mode]
    weights = item["weights"]
    pipe = Pipeline(list(weights))
    starts = np.arange(0, max(1, len(a) - 15999), 8000)
    for start in range(0, len(starts), 256):
        i = max(0, start - 4)
        end = min(len(starts), start + 256)
        j = min(len(starts), end + 4)
        w = np.stack([x for _, x in windows(a[starts[i] : starts[j - 1] + 16000])])
        assert len(w) == j - i
        z = combine(weights, pipe.scores(w, np.zeros(len(w), int)))
        for k in range(start, end):
            score = float(z[k - i])
            yield float(starts[k] / 16000), score, int(score >= item["threshold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--mode", choices=["context", "single", "wide"], default="context"
    )
    opt = parser.parse_args()
    print("start_s,score,dog")
    for t, z, y in offline(signal(opt.audio), opt.mode):
        print(f"{t:.2f},{z:.8f},{y}")
