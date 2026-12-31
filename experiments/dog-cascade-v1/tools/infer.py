"""Apply the deployed high-recall stream filter before invoking INT8 TFLite on a WAV file."""

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from audio4 import HOP, SR, signal
from freeze import blend
from network import infer, original
from replay import compile_stream, run_clip
from support import FRONT, LEVELS, MODES, check_frozen


def detect(path, mode="accuracy", kind="raw", r=1000, fused=False):
    cfg = check_frozen()["networks"][mode]
    if fused and r != 990:
        raise ValueError("Fused score is calibrated for 990 only")
    w = signal(path)
    if len(w) < SR:
        w = np.pad(w, (0, SR - len(w)))
    x = (
        np.clip(np.rint(w[: len(w) // HOP * HOP] * 32768), -32768, 32767)
        .astype("i2")
        .reshape(-1, HOP)
    )
    with tempfile.TemporaryDirectory(prefix="dogrun_") as td:
        lib = compile_stream(td, kind, r, mode)
        q, g, keep = run_clip(lib, x)
    z, raw, sent, _ = infer(mode, q, keep)
    if fused:
        spec = cfg[kind]["fused"]
        p = blend(z, g, spec["alpha32"]) >= spec["cut32"]
    elif "cutq" in cfg:
        p = z >= cfg["cutq"]
    else:
        p = original(raw, cfg)
    assert sent == keep.sum()
    return g, keep, z, keep & p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--profile", choices=MODES, default="accuracy")
    parser.add_argument("--gate", choices=FRONT, default="raw")
    parser.add_argument(
        "--target",
        type=int,
        choices=LEVELS,
        default=1000,
        help="development gate recall target in per mille",
    )
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    if args.fused and args.target != 990:
        parser.error("use --target 990 with --fused")
    g, keep, z, p = detect(args.wav, args.profile, args.gate, args.target, args.fused)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["start_s", "end_s", "gate_score", "called", "network_score", "dog"])
    for i in range(len(p)):
        out.writerow(
            [
                i / 2,
                i / 2 + 1,
                int(g[i]),
                int(keep[i]),
                int(z[i]) if keep[i] else "",
                int(p[i]),
            ]
        )
    print(f"{len(p)} windows, {keep.sum()} network calls", file=sys.stderr)


if __name__ == "__main__":
    main()
