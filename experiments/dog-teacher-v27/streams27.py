"""Compute recording-local, permutation-invariant evidence from separated signals.
Class scores and one embedding per window are cached. Do not save the separated audio.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index, waves
from fit12 import boundaries
from scipy.ndimage import maximum_filter1d
from scipy.special import softmax
from semantic import Semantic
from trial27 import separate

# Zero-based YAMNet indices: voice, animals, dog, feline and other environments.
COL = np.r_[0:100, 132, 494, 495, 496, 497, 498, 499, 500, 501, 502]
DIM = len(COL) + 4


def frames(x):
    if len(x) < 16000:
        x = np.pad(x, (0, 16000 - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, 16000)[::8000]


def annotate(net, parts):
    # (windows,tracks,samples). The same normalization applies to the control.
    yy = parts.reshape(-1, 16000)
    level = np.maximum(1.0e-7, np.sqrt(np.mean(yy**2, 1)))
    peak = np.maximum(1.0e-7, np.max(abs(yy), 1))
    gain = np.minimum(20.0, 0.08 / np.maximum(level, 0.001))

    def run(i):
        return net.infer(yy[i : i + 96] * gain[i : i + 96, None])

    bouts = [run(i) for i in range(0, len(yy), 96)]
    p, h = [np.vstack(z) for z in zip(*bouts, strict=True)]
    a = yy.reshape(-1, 10, 1600)
    env = (np.mean(a**2, axis=-1) + 1.0e-12) ** 0.5
    levels = np.column_stack([level, peak, env.min(1), env.max(1)])
    z = np.column_stack([p[:, COL], np.log(levels)])
    return z.reshape(*parts.shape[:2], DIM), h.reshape(*parts.shape[:2], -1)


def capture(run, net, x):
    streams = run(x)
    if streams.shape != (8, len(x)) or not np.isfinite(streams).all():
        raise ValueError("separated signal")
    delta = abs(streams.sum(0) - x).max()
    if delta > 3.0e-5 * max(1.0, abs(x).max()):
        raise ValueError("bad mixture")
    a = np.stack([frames(x)] + [frames(y) for y in streams], 1)
    q, h = annotate(net, a)
    # Weak acoustic query across sources, informed by up to one second of context.
    dog = q[:, 1:, 69:76].max(2)
    room = q[:, 1:, 40]
    stray = q[:, 1:, 76:81].max(2)
    voice = q[:, 1:, 0]
    gain = (q[:, 1:, -4] - q[:, 0:1, -4]).clip(-7, 0)
    support = maximum_filter1d(dog, 5, axis=0, mode="nearest")
    score = (
        np.log(0.002 + dog + 0.24 * room + 0.20 * support)
        + 0.16 * gain
        - 0.7 * stray
        - 0.30 * voice
    )
    best = score.argmax(1)
    pick = np.arange(len(best))
    embedding = h[pick, best + 1]
    weights = softmax(2.2 * score, axis=1)
    combined = (a[:, 1:, :] * weights[:, :, None]).sum(1)
    residual = a[:, 0] - a[pick, best + 1]
    b, _ = annotate(net, np.stack([combined, residual], 1))
    return np.concatenate([q, b], 1), embedding


def produce(p, run, net):
    g, st = boundaries(p)
    root = CACHE / p
    done = root / "separated27.done"
    data = root / "sep27.npy"
    emb = root / "stem27.npy"
    if done.exists():
        if not (data.is_file() and emb.is_file()):
            raise ValueError("missing streams")
        return
    resume = root / "separated27.position"
    retry = int(resume.read_text()) if resume.exists() else 0
    mode = "r+" if retry else "w+"
    values = np.lib.format.open_memmap(
        data, mode=mode, dtype="f", shape=(len(g), 11, DIM)
    )
    vectors = np.lib.format.open_memmap(
        emb, mode=mode, dtype="f2", shape=(len(g), 1024)
    )
    count = len(index(p)["files"])
    if retry < 0 or retry > count:
        raise ValueError("invalid checkpoint")
    print("begin", p, count, retry, time.strftime("%T"), flush=True)
    t = time.time()
    for i, (_, x) in enumerate(waves(p)):
        if i < retry:
            continue
        z, v = capture(run, net, x)
        s = slice(st[i], st[i + 1] if i + 1 < count else len(g))
        if (
            values[s].shape != z.shape
            or not np.isfinite(z).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("time grid")
        values[s] = z
        vectors[s] = v
        if (i + 1) % 32 == 0 or i + 1 == count:
            values.flush()
            vectors.flush()
            resume.write_text(str(i + 1))
        if (i + 1) % 64 == 0 or i == retry or i + 1 == count:
            print(
                p,
                i + 1,
                count,
                round(time.time() - t, 1),
                time.strftime("%T"),
                flush=True,
            )
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ValueError(p)
    del values, vectors
    done.write_text(str(len(g)) + " rows\n")
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tagger", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(1)
    stream = separate(args.device)
    net = Semantic(args.v8 / "yamnet.h5", args.tagger)
    for p in args.parts:
        produce(p, stream, net)
