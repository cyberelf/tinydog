"""Repeat full waveform inference on seven files, including a multi-block recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from frames import CACHE, ROOT
from infer import Detector


def check(dev, v6, v8):
    torch.set_num_threads(4)
    out = []
    for mode, part, ix in [
        ("room", "fresh", [256, 452, 631, 796, 667]),
        ("strong", "test", [93]),
    ]:
        det = Detector(mode, dev, v6, v8)
        from audio4 import signal

        labels = json.loads((ROOT / "local" / f"{part}.json").read_text())
        files = json.loads((CACHE / part / "manifest.json").read_text())["files"]
        if part == "test":
            ix.append(max(range(len(files)), key=lambda i: files[i][1]))
        else:
            pcm = np.memmap(CACHE / part / "pcm.bin", mode="r", dtype="f").reshape(
                -1, 160000
            )
        for i in ix:
            name, n, _, _ = files[i]
            w = np.array(pcm[i, :n]) if part == "fresh" else signal(name)
            pred = det.predict(w)
            expected = labels[i]["predictions"]["confirmed"]
            exact = [list(q) for q in pred] == expected
            print(dev, mode, i, len(w), len(pred), len(expected), exact, flush=True)
            out.append(
                dict(
                    part=part,
                    recording=i,
                    samples=len(w),
                    expected=len(expected),
                    found=len(pred),
                    exact=exact,
                )
            )
        del det
    (ROOT / "results" / f"recheck_{dev}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    if not all(r["exact"] for r in out):
        raise ValueError("event boundaries differ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", type=Path, required=True)
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    arg = ap.parse_args()
    check(arg.device, arg.v6, arg.v8)
