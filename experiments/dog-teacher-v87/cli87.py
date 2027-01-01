"""End-to-end check of the installed detector on short and multi-block stereo input."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent


def signals(d):
    for k, n in [("long", 12.37), ("short", 0.41)]:
        t = np.arange(round(n * 24000)) / 24000.0
        a = np.random.default_rng(678).normal(0.0, 0.012, len(t))
        b = a + 0.013 * np.sin(2 * np.pi * (120 * t + 90 * t * t))
        sf.write(d / (k + ".wav"), np.column_stack([a, b]), 24000, subtype="PCM_16")


def check(d, b):
    def read(k):
        return json.loads((d / (b + k + ".json")).read_text())

    a, q, s = read("long"), read(".tail"), read("short")
    assert len(a) == 23 and len(q) == 24 and len(s) == 1 and s[0]["end"] == 0.41
    assert q[-1]["end"] == 12.37 and q[-1]["start"] == 11.37 and q[-1]["tail"]
    assert all(
        x["detected"] == y["detected"]
        and x["start"] == y["start"]
        and x["end"] == y["end"]
        for x, y in zip(a, q)
    )
    return dict(
        short=len(s),
        long=len(a),
        extra=len(q) - len(a),
        begin=q[-1]["start"],
        end=q[-1]["end"],
        flips=0,
        maximum=max(abs(x["margin"] - y["margin"]) for x, y in zip(a, q)),
    )


def inspect(d):
    return {b: check(d, b) for b in ["home", "voice"]}


def execute(d, args):
    signals(d)
    for b in ["home", "voice"]:
        for k in ("short", "long", ".tail"):
            base = "long" if k == ".tail" else k
            cmd = [
                sys.executable,
                ROOT / "run87.py",
                d / (base + ".wav"),
                "--branch",
                b,
                "--assets",
                args.assets.resolve(),
                "--v8",
                args.v8.resolve(),
                "--device",
                args.device,
                "--scratch",
                d,
            ]
            if k == ".tail":
                cmd.append("--cover-tail")
            with (d / (b + k + ".json")).open("wb") as f:
                subprocess.run(cmd, check=True, cwd=d, stdout=f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", type=Path)
    ap.add_argument(
        "--assets", type=Path, default=ROOT.parent / "dog-teacher-v68" / "assets"
    )
    ap.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--scratch", type=Path)
    a = ap.parse_args()
    if a.inspect:
        result = inspect(a.inspect)
    else:
        with tempfile.TemporaryDirectory(dir=a.scratch) as f:
            execute(Path(f).resolve(), a)
            result = inspect(Path(f))
    print(result)
    (ROOT / "results/cli87.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
