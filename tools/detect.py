"""Run the actual integer H2 code on a mono WAV. No model download."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import wave
from check import PORT, VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav")
    p.add_argument("--size", choices=VARIANTS, default="micro")
    p.add_argument("--home", action="store_true", help="use the H2 household threshold")
    opt = p.parse_args()
    src = PORT / opt.size
    with wave.open(opt.wav, "rb") as wav, tempfile.TemporaryDirectory() as d:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ) or wav.getnframes() < 16000:
            p.error("need at least one second of 16 kHz, mono, signed 16-bit PCM WAV")
        exe = Path(d) / "stream"
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-O2",
                "-std=c11",
                "-I",
                src,
                src / "dog.c",
                Path(__file__).with_name("stream.c"),
                "-o",
                exe,
            ],
            check=True,
        )
        with subprocess.Popen(
            [exe, "home" if opt.home else "default"], stdin=subprocess.PIPE
        ) as proc:
            with proc.stdin:
                while chunk := wav.readframes(16000):
                    proc.stdin.write(chunk)
            if proc.wait():
                raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
