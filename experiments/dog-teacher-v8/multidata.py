"""Aligned inference with the same 10 s chunks as V6."""

import argparse
from pathlib import Path
import numpy as np
from audio4 import chunks
from mobile import MultiScale
from extract import records


def scan(net, part, tag, bs):
    probs = []
    labels = []
    batch = []

    def flush():
        a = net.aligned(np.stack([t[1] for t in batch]))
        for (name, _, ix), v in zip(batch, a, strict=True):
            labels.extend([name] * len(ix))
            probs.append(v[ix])
        batch.clear()

    for name, w in records(part):
        for pcm, _, slots, _ in chunks(w):
            batch.append((name, pcm, slots))
            if len(batch) == bs:
                flush()
    if batch:
        flush()
    target = np.load(part + ("_yam.npz" if part in ("room", "strong") else "_x.npz"))[
        "paths"
    ]
    order = {k: i for i, k in enumerate(dict.fromkeys(target))}
    index = np.argsort([order[k] for k in labels], kind="stable")
    assert np.array_equal(np.array(labels)[index], target)
    np.save(part + "_" + tag + ".npy", np.concatenate(probs)[index])
    print(part, tag, len(labels), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("tag")
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    net = MultiScale(Path("eff") / (a.tag + ".pt"), a.device)
    for part in a.parts:
        scan(net, part, a.tag, a.batch)
