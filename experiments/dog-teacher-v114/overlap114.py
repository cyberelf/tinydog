"""Sensitivity check for the upstream 5 s hop, native 64 ms grid and 0.5 s merge.
Uses V11 weights and frontend on the same mono inputs as the main comparison.
See TheronWang/canine-word, 1_preprocessing/sed/inference/second_cut.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, interp, waves
from canine import DOG_HASH, DogSED, dense

from infer114 import digest, inputs

CUT = 0.671329140663147
BLOCK = 160000
STEP = 80000
FRAME = 1024


def chunks(n):
    return 1 if n <= BLOCK else n // STEP


def merge(probs, n):
    """Combine overlapping native-frame decisions, crop padding and group active runs."""
    k = chunks(n)
    if probs.shape != (k, 156) or not np.isfinite(probs).all():
        raise ValueError("bad native output")
    total = (k + 1) * STEP
    scores = np.zeros(total // FRAME, dtype="f")
    for i, block in enumerate(probs):
        j = i * (STEP // FRAME)
        scores[j : j + 156] = np.maximum(scores[j : j + 156], block)
    if k > 1:
        scores = scores[: -max(1, (total - n) // FRAME)]
    x = np.flatnonzero(scores >= CUT)
    if not len(x):
        return []
    # Gaps of 7 native bins are 448 ms and 8 bins are 512 ms.
    cuts = np.flatnonzero((np.diff(x) - 1) * FRAME >= 8000) + 1
    out = []
    for run in np.split(x, cuts):
        a, b = int(run[0]) * FRAME, min(n, (int(run[-1]) + 1) * FRAME)
        if a < b:
            out.append((a / 16000, b / 16000))
    return out


def network(net, batch):
    # Read the classifier outputs before V11's 40 ms interpolation.
    values = []

    def capture(module, args, result):
        values.append(dense(result[0], net.head, "dense"))

    h = net.rnn.register_forward_hook(capture)
    try:
        for pos in range(0, len(batch), 6):
            raw40 = net(batch[pos : pos + 6])
            if not np.array_equal(raw40, interp(values[-1])):
                raise ValueError("unaligned V11 forward pass")
    finally:
        h.remove()
    return torch.sigmoid(torch.cat(values)).numpy()[:, :, 0]


def infer(net, part):
    base = CACHE / part
    path = base / "overlap114.json"
    if path.exists():
        raise FileExistsError("use a clean prediction directory")
    expected = inputs(part)
    segments = []
    queue = []
    lengths = []

    def flush():
        x = network(net, np.stack(queue))
        pos = 0
        for n in lengths:
            end = pos + chunks(n)
            segments.append(merge(x[pos:end], n))
            pos = end
        if pos != len(x):
            raise ValueError("bad accounting")
        queue.clear()
        lengths.clear()

    for _, w in waves(part):
        n = len(w)
        k = chunks(n)
        wave = np.pad(w, (0, (k + 1) * STEP - n))
        queue.extend(wave[i * STEP : i * STEP + BLOCK] for i in range(k))
        lengths.append(n)
        if len(queue) >= 36:
            flush()
            print(part, len(segments), flush=True)
    if queue:
        flush()
    if inputs(part) != expected:
        raise ValueError("inputs changed")
    info = {
        "inputs": expected,
        "weight": DOG_HASH,
        "threshold": CUT,
        "device": net.device,
        "segments": segments,
    }
    path.write_text(json.dumps(info, separators=(",", ":")) + "\n")
    print(part, len(segments), digest(path), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "parts", nargs="+", choices=("event", "play", "background", "animals", "valid")
    )
    ap.add_argument("--assets", type=Path, default=Path("."))
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = ap.parse_args()
    torch.set_num_threads(3)
    model = DogSED(args.assets, args.device)
    for p in args.parts:
        infer(model, p)
