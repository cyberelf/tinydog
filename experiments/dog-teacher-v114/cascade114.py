"""Check the authors' candidate filter and separation stages on the same 16 kHz input.
An offline local implementation. Does not use labels and does not update any weights.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, waves
from canine import DOG_HASH, DogSED
from scipy.signal import resample_poly

from gate114 import GATE, Gate, candidates
from infer114 import digest, inputs
from overlap114 import BLOCK, CUT, STEP, chunks, merge, network


def gate_pass(gate, part):
    dest = CACHE / part / "gate114.json"
    if dest.exists():
        raise FileExistsError("old gate result")
    before = inputs(part)
    spans = []
    short = 0
    start = time.monotonic()
    for i, (_, w) in enumerate(waves(part)):
        x = resample_poly(w, 2, 1).astype("f")
        if len(x) < 9920:
            x = np.pad(x, (0, 9920 - len(x)))
            short += 1
        prob = gate(x)[: len(w) // 160 + 1]
        spans.append(candidates(prob, len(w)))
        if i % 50 == 0:
            print("gate", part, i + 1, round(time.monotonic() - start, 1), flush=True)
    if inputs(part) != before:
        raise ValueError("changed input")
    info = {"inputs": before, "short": short, "cut": GATE, "candidates": spans}
    dest.write_text(json.dumps(info, separators=(",", ":")) + "\n")
    lengths = [(b - a) / 16000 for row in spans for a, b in row]
    print(
        part,
        len(spans),
        len(lengths),
        round(sum(lengths), 2),
        round(max(lengths, default=0), 2),
        "padded",
        short,
        digest(dest),
        flush=True,
    )


def separator(assets, tokenizer):
    import mlx.core as mx
    import prompt69
    from assets69 import NET, load
    from metal69 import Separator

    mx.set_cache_limit(1024**3)
    w = load(assets / "sep69", NET)["state_dict"]
    original = prompt69.TEXT
    try:
        prompt69.TEXT = ("Dog",)
        query = prompt69.questions(tokenizer, w)
    finally:
        prompt69.TEXT = original
    state = {
        k.removeprefix("ss_model."): v
        for k, v in w.items()
        if k.startswith("ss_model.")
    }
    return Separator(state, query, True)


def isolate(net, signal):
    # Bring the shared source to AudioSep's rate, with a bounded working set.
    x = resample_poly(signal, 2, 1)
    if len(x) <= 32 * 32000:
        y = net.infer(x[None])[0]
    else:
        y = np.empty_like(x)
        for a in range(0, len(x), 24 * 32000):
            b = min(a + 24 * 32000, len(x))
            l = max(a - 4 * 32000, 0)
            r = min(b + 4 * 32000, len(x))
            y[a:b] = net.infer(x[None, l:r])[0, a - l : b - l]
    if not np.isfinite(y).all():
        raise ValueError("nonfinite waveform")
    pcm = np.clip(np.rint(y * 32767), -32768, 32767).astype("<i2")
    return resample_poly(pcm.astype("f") / 32768, 1, 2).astype("f")


def second_pass(net, sep, part):
    base = CACHE / part
    gate = base / "gate114.json"
    cut = json.loads(gate.read_text())
    if cut["inputs"] != inputs(part) or cut["cut"] != GATE:
        raise ValueError("candidate cache mismatch")
    dest = base / "cascade114.json"
    if dest.exists():
        raise FileExistsError("old cascade result")
    table = {name: [[] for _ in cut["candidates"]] for name in ("raw", "isolated")}
    queue = []
    pending = []

    def flush():
        scores = network(net, np.stack(queue))
        pos = 0
        for i, a, n, name in pending:
            stop = pos + chunks(n)
            for l, r in merge(scores[pos:stop], n):
                table[name][i].append([l + a / 16000, r + a / 16000])
            pos = stop
        if pos != len(scores):
            raise ValueError("alignment")
        pending.clear()
        queue.clear()

    start = time.monotonic()
    for i, ((_, w), periods) in enumerate(
        zip(waves(part), cut["candidates"], strict=True)
    ):
        for a, b in periods:
            if not 0 <= a < b <= len(w):
                raise ValueError("bounds")
            x = w[a:b]
            for name, v in [("raw", x), ("isolated", isolate(sep, x))]:
                if len(v) != len(x):
                    raise ValueError("resampling")
                k = chunks(len(v))
                buf = np.pad(v, (0, (k + 1) * STEP - len(v)))
                queue.extend(buf[j * STEP : j * STEP + BLOCK] for j in range(k))
                pending.append((i, a, len(v), name))
            if len(queue) >= 24:
                flush()
        if i % 40 == 0:
            print(
                "second pass",
                part,
                i + 1,
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if queue:
        flush()
    result = {"gate": digest(gate), "weight": DOG_HASH, "cut": CUT, "segments": table}
    dest.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        "complete", part, digest(dest), round(time.monotonic() - start, 1), flush=True
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["gate", "detect"])
    ap.add_argument(
        "parts", nargs="+", choices=["valid", "event", "play", "animals", "background"]
    )
    ap.add_argument("--assets", type=Path, default=Path("."))
    ap.add_argument("--sep", type=Path, default=Path("."))
    ap.add_argument("--tokenizer", type=Path, default=Path("."))
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = ap.parse_args()
    torch.set_num_threads(3)
    if args.action == "gate":
        gate = Gate(args.assets / "panns.pth", args.device)
        for part in args.parts:
            gate_pass(gate, part)
    else:
        sep = separator(args.sep, args.tokenizer)
        net = DogSED(args.assets, args.device)
        for part in args.parts:
            second_pass(net, sep, part)
