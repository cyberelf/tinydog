"""Single-stream CPU inference. Runtime dependencies are NumPy and ONNX Runtime."""

from pathlib import Path
import argparse
import time
import json
import sys

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
RATE = 16000
STEP = 1600
LENGTH = 15600
DIM = 1565
N = 15


class Session:
    def __init__(self, where, threads=1):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(
            str(where), sess_options=opt, providers=["CPUExecutionProvider"]
        )
        self.name = [a.name for a in self.net.get_inputs()]

    def predict(self, *xs):
        return self.net.run(None, dict(zip(self.name, xs, strict=True)))[0]


class Fast:
    def __init__(self, folder, mode, threads=1):
        self.mel = Session(folder / "features.onnx", threads)
        self.head = Session(folder / (mode + ".onnx"), threads)
        with np.load(folder / "bank.npz") as f:
            self.hann = f["hann"]
            self.bank = f["bank"]

    def feature(self, audio):
        frames = np.lib.stride_tricks.sliding_window_view(audio[:LENGTH], 400)[::160]
        freq = np.abs(np.fft.rfft(frames * self.hann, n=512)).astype("f")
        x = np.log(freq @ self.bank + 0.001).reshape(1, 1, 96, 64)
        return self.mel.predict(x)[0]

    def feed(self, s, pcm):
        t = time.perf_counter_ns()
        if pcm.ndim != 1 or not (0 < len(pcm) <= STEP) or s.finish:
            raise ValueError("tick")
        if pcm.dtype == np.int16:
            pcm = pcm.astype("f") / 32768.0
        if pcm.dtype != np.float32 or not np.isfinite(pcm).all():
            raise ValueError("float32 or PCM16 required")
        k = len(pcm)
        s.finish = k < STEP
        s.audio[:-k] = s.audio[k:].copy()
        s.audio[-k:] = pcm
        v = self.feature(s.audio)
        s.x[0, :-1] = s.x[0, 1:].copy()
        s.x[0, -1] = v
        s.seen = min(N, s.seen + 1)
        s.valid[0, -s.seen :, 0] = 1.0
        score = float(self.head.predict(s.x, s.valid)[0])
        ok = score >= s.cut
        alert = ok and (s.last is None or s.end - s.last >= 24000)
        s.end += k
        if ok:
            s.last = s.end
        return dict(
            score=score,
            active=ok,
            alarm=alert,
            heard=s.end / RATE,
            compute_ms=(time.perf_counter_ns() - t) / 1.0e6,
        )


class State:
    def __init__(self, cut):
        self.audio = np.zeros(LENGTH, dtype="f")
        self.x = np.zeros((1, N, DIM), dtype="f")
        self.valid = np.zeros((1, N, 1), dtype="f")
        self.cut = float(cut)
        self.last = None
        self.seen = self.end = 0
        self.finish = False


def inputs(f):
    if f == "-":
        while True:
            x = sys.stdin.buffer.read(STEP * 2)
            if not x:
                break
            yield np.frombuffer(x, dtype="<i2")
    else:
        import soundfile as sf

        with sf.SoundFile(f) as src:
            if src.channels != 1 or src.samplerate != RATE:
                raise ValueError("16 kHz mono required")
            while True:
                x = src.read(STEP, dtype="float32")
                if not len(x):
                    break
                yield x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["voice", "room"], required=True)
    p.add_argument("--cut", type=float)
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--all", action="store_true")
    p.add_argument("file", help="16 kHz mono WAV or - for little-endian PCM16")
    a = p.parse_args()
    net = Fast(a.models, a.mode)
    s = State(a.cut if a.cut is not None else (0.75 if a.mode == "voice" else 1.25))
    for b in inputs(a.file):
        row = net.feed(s, b)
        if row["alarm"] or a.all:
            print(json.dumps(row), flush=True)
