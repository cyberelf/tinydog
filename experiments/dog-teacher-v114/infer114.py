"""Frozen V11 DogSED predictions. Audio and chunk boundaries only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from canine import DOG_HASH, DogSED, save_tracks
from frames import CACHE


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def inputs(part):
    return {name: digest(CACHE / part / name) for name in ("manifest.json", "pcm.bin")}


def infer(net, part, batch):
    base = CACHE / part
    p = base / "canine.bin"
    record = base / "frozen114.json"
    if p.exists() or record.exists():
        raise FileExistsError("Use a clean prediction directory")
    expected = inputs(part)
    save_tracks(net, "canine", part, batch)
    if inputs(part) != expected:
        raise ValueError("inputs changed")
    info = {
        "weight": DOG_HASH,
        "device": net.device,
        "batch": batch,
        "inputs": expected,
        "prediction": digest(p),
    }
    record.write_text(json.dumps(info, indent=2) + "\n")
    print(part, info["prediction"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "parts", nargs="+", choices=("valid", "event", "background", "play", "animals")
    )
    parser.add_argument("--assets", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = DogSED(args.assets, args.device)
    for part in args.parts:
        infer(model, part, args.batch)
