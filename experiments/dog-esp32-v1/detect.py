"""Replay 16 kHz mono 16-bit PCM WAV through a matching native Micro runner."""

import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--profile",
        help="Model profile (default: primary profile in the bundled frozen.json)",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    native = json.loads((root / "native.json").read_text())
    if args.profile is None:
        lock = root / "results/frozen.json"
        args.profile = (
            json.loads(lock.read_text())["primary"] if lock.exists() else "accuracy"
        )
    if args.profile not in native or not args.profile.isalnum():
        parser.error("Choose a profile from " + ", ".join(native))
    folder = root / "profiles" / args.profile
    exe = folder / "tinydog-macos-arm64"
    model = folder / "dog.tflite"
    hashes = native[args.profile]
    for path in (exe, model):
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            parser.error(f"Unexpected binary or model in {folder}")
    sizes = {"PERSISTENT": 60, "WORK": 104}
    header = folder / "params.hpp"
    if header.exists():
        for line in header.read_text().splitlines():
            for label in sizes:
                if line.startswith(f"#define TINYDOG_{label}_KIB "):
                    sizes[label] = int(line.split()[2])
    with wave.open(str(args.wav), "rb") as audio:
        fmt = audio.getnchannels(), audio.getsampwidth(), audio.getframerate()
        if fmt != (1, 2, 16000) or audio.getcomptype() != "NONE":
            parser.error("Expected uncompressed mono 16-bit PCM at 16 kHz")
        n = audio.getnframes()
        if not n:
            parser.error("Empty audio")
        with subprocess.Popen(
            [exe, model, *(str(n * 1024) for n in sizes.values())],
            stdin=subprocess.PIPE,
        ) as app:
            for start in range(0, n, 16000):
                count = min(16000, n - start)
                data = audio.readframes(count)
                if len(data) != count * 2:
                    parser.error("Truncated audio")
                app.stdin.write(data)
            # Same short-file rule as the historical test. Ignore trailing partial hops.
            if n < 16000:
                app.stdin.write(bytes((16000 - n) * 2))
            app.stdin.close()
            if app.wait():
                parser.error(f"Micro runner exited with {app.returncode}")


if __name__ == "__main__":
    main()
