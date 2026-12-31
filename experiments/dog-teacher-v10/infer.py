"""Offline inference on an arbitrary local audio file. No annotation input."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from confirm import detect
from decode_events import models
from events import Clip, matrix
from frames import ROOT, SOURCES, Net, acoustic, grid


def config(dev, mode):
    return json.loads((ROOT / "results" / f"confirm_{dev}.json").read_text())["models"][
        mode
    ]["cfg"]


class Detector:
    def __init__(self, branch, device, v6, v8, mode="confirmed"):
        sys.path[0:0] = [str(v8), str(v6)]
        self.models = models(branch)
        self.cfg = config({"room": "cal", "strong": "valid"}[branch], mode)
        self.extractors = {s: Net(s, device, v8) for s in SOURCES}

    def predict(self, w):
        source = {k: [] for k in SOURCES}
        for x, _, use in grid(w):
            for name, net in self.extractors.items():
                source[name].append(net(x[None])[0, use].astype("f2"))
        energy = acoustic(w)
        features = matrix({k: np.concatenate(v) for k, v in source.items()}, energy)
        c = Clip("audio", len(w), features, energy.reshape(-1))
        return detect(c, self.models, self.cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--branch", choices=["room", "strong"], default="room")
    parser.add_argument(
        "--mode",
        choices=["confirmed", "localize", "balanced", "valley"],
        default="confirmed",
    )
    parser.add_argument("--v6", type=Path, default=ROOT.parent / "dog-teacher-v6")
    parser.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    detector = Detector(
        args.branch, args.device, args.v6.resolve(), args.v8.resolve(), args.mode
    )
    from audio4 import signal

    for file in args.files:
        iv = detector.predict(signal(file))
        print(
            json.dumps(
                dict(file=str(file), events_seconds=iv, count=len(iv)),
                ensure_ascii=False,
            )
        )
