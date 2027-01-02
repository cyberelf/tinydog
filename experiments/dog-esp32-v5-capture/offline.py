"""V5 home detector and capture round trip for one 16 kHz mono PCM16 WAV."""

import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
import subprocess
import wave
from pathlib import Path

from receive import RATE, Files, Receiver

THRESHOLDS = {
    "preserve": -0.48463839292526245,
    "hybrid": -0.27694374322891235,
    "any": -0.8051445484161377,
}
HERE = Path(__file__).resolve().parent


def transport(lib, pcm, scores, mode="preserve", gap=-1):
    if len(pcm) % 2 or len(scores) % 4:
        raise ValueError("misaligned PCM or scores")
    capacity = len(pcm) + 128 * (len(pcm) // 16000 + 5)
    buf = ct.create_string_buffer(capacity)
    fn = lib.simulate
    fn.argtypes = [
        ct.c_char_p,
        ct.c_int,
        ct.c_char_p,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
    ]
    n = fn(
        pcm,
        len(pcm) // 2,
        scores,
        len(scores) // 4,
        THRESHOLDS[mode],
        buf,
        capacity,
        gap,
    )
    if n < 0:
        raise ValueError(f"Capture simulation failed ({n})")
    return buf.raw[:n]


def predict(root, pcm):
    folder = root / "profiles/home"
    exe = folder / "tinydog-macos-arm64"
    model = folder / "dog.tflite"
    expected = json.loads((root / "native.json").read_text())["home"]
    for f in (exe, model):
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected[f.name]:
            raise ValueError(f"Unexpected file in {folder}")
    result = subprocess.run(
        [exe, model, "61440", "106496"], input=pcm, check=True, capture_output=True
    )
    import array

    return array.array(
        "f",
        (
            float(x["score"])
            for x in csv.DictReader(io.StringIO(result.stdout.decode()))
        ),
    ).tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path)
    p.add_argument("output", type=Path, help="New directory")
    p.add_argument("--mode", choices=THRESHOLDS, default="preserve")
    p.add_argument("--library", type=Path, default=HERE / "capture.dylib")
    p.add_argument("--bundle", type=Path, default=HERE.parent / "dog-esp32-v5")
    a = p.parse_args()
    with wave.open(str(a.wav), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, RATE, 2):
            p.error("Expected 16 kHz mono PCM16 WAV")
        n = f.getnframes()
        pcm = f.readframes(n)
    if n < 16000 or len(pcm) != 2 * n:
        p.error("Need one second of complete audio to prime the model")
    scores = predict(a.bundle, pcm)
    wire = transport(ct.CDLL(str(a.library.resolve())), pcm, scores, a.mode)
    files = Files(a.output)
    sink = Receiver(files)
    sink.feed(wire)
    sink.finish()
    if sink.errors or files.count != files.total:
        raise RuntimeError("Capture stream corrupt")
    print(f"{files.total} complete clips from {n / RATE:.3f} s. Output in {a.output}")


if __name__ == "__main__":
    main()
