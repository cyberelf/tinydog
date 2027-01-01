"""16 kHz mono PCM stream. No future samples, label readers or look-ahead in feed()."""

import argparse
import json
from collections import deque
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np
import torch
from causal104 import Net
from event102 import GAP
from semantic import Semantic

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RATE = 16000
STEP = 1600
LENGTH = 15600
CONTEXT = 15
SEEDS = (10403, 10427)


def load_head(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(d["mu"], d["scale"], "early", 80)
    net.load_state_dict(d)
    return net.eval()


def front(prob, emb):
    z = np.log(0.00001 + prob) - np.log(1.00001 - prob)
    return np.concatenate(
        [z[67:81], z[[0, 36, 38, 40, 41, 132]], emb.astype("f2").astype("f"), z]
    ).astype("f")


class State:
    def __init__(self, threshold, gap=GAP):
        self.threshold = float(threshold)
        self.reset_after = int(round(gap * RATE))
        self.recent = deque(maxlen=CONTEXT)
        self.samples = 0
        self.last = None
        self.audio = np.zeros(RATE, dtype="f")
        self.finished = False


class Live:
    def __init__(self, asset, folder, mode):
        if mode not in ("room", "voice"):
            raise ValueError("policy")
        self.encoder = Semantic(asset, "cpu")
        self.models = [load_head(folder / f"{mode}_early_{s}.pt") for s in SEEDS]
        self.mode = mode

    @torch.inference_mode()
    def feed(self, state, block):
        start = perf_counter_ns()
        block = np.asarray(block)
        if state.finished or block.ndim != 1 or not 0 < len(block) <= STEP:
            raise ValueError("expected a single tick")
        if block.dtype == np.int16:
            block = block.astype("f") / 32768.0
        if block.dtype != np.float32 or not np.isfinite(block).all():
            raise ValueError("need float32 or PCM16")
        n = len(block)
        state.finished = n < STEP
        state.audio[: LENGTH - n] = state.audio[n:LENGTH].copy()
        state.audio[LENGTH - n : LENGTH] = block
        p, x = self.encoder.infer(state.audio[None])
        state.recent.append(front(p[0], x[0]))
        batch = torch.from_numpy(np.stack(state.recent, axis=0)[None])
        output = (
            torch.stack([model(batch)[0, -1] for model in self.models]).mean(0).numpy()
        )
        score = float(0.6 * output[4] + 0.4 * output[5])
        positive = score >= state.threshold
        alarm = positive and (
            state.last is None or state.samples - state.last >= state.reset_after
        )
        state.samples += n
        if positive:
            state.last = state.samples
        elapsed = perf_counter_ns() - start
        return dict(
            heard=state.samples / RATE,
            alarm=bool(alarm),
            active=bool(positive),
            score=score,
            compute_ms=elapsed / 1.0e6,
        )


def blocks(path):
    if path == "-":
        while True:
            b = sys.stdin.buffer.read(STEP * 2)
            if not b:
                return
            if len(b) % 2:
                raise ValueError("incomplete PCM16 sample")
            yield np.frombuffer(b, "<i2")
    else:
        import soundfile as sf

        with sf.SoundFile(path, "r") as f:
            if f.channels != 1 or f.samplerate != RATE:
                raise ValueError("16 kHz mono required")
            while True:
                b = f.read(STEP, dtype="float32")
                if not len(b):
                    return
                yield b


def args(p):
    p.add_argument("--yam", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--threads", type=int, default=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    args(p)
    p.add_argument("--mode", required=True, choices=["voice", "room"])
    p.add_argument("--cut", type=float)
    p.add_argument(
        "file",
        help="16 kHz mono WAV/FLAC, or - for raw 16-bit signed mono little endian",
    )
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    live = Live(a.yam, a.models, a.mode)
    state = State((0.75 if a.mode == "voice" else 1.25) if a.cut is None else a.cut)
    for block in blocks(a.file):
        value = live.feed(state, block)
        if value["alarm"] or a.all:
            print(json.dumps(value), flush=True)
