"""Lock the two models, proposal selection and comparison protocol before scoring."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def status():
    files = [
        "frames.py",
        "events.py",
        "decode_events.py",
        "confirm.py",
        "infer.py",
        "train_events.py",
        "targets.py",
        "tune.py",
        "calibrate.py",
        "event_metrics.py",
        "predict.py",
    ]
    files += [
        f"results/{kind}_{part}.json"
        for part in ["cal", "valid"]
        for kind in ["choice", "confirm"]
    ]
    heads = [
        f"models/{name}_{seed}.safetensors"
        for name in ("room", "strong")
        for seed in (101, 103, 107)
    ]
    for name in files + heads:
        if not (ROOT / name).exists():
            raise FileNotFoundError(name)
    return dict(
        primary="confirmed",
        selection="cal for fresh, valid for test. Mean over three adjacent thresholds.",
        comparisons={"fresh": "joint9 and grouped_peaks", "test": "vocal8"},
        event_iou=[0.3, 0.5],
        window="Any positive duration of intersection; 1s windows at 0.5s stride",
        files={p: sha(ROOT / p) for p in files},
        heads={p: sha(ROOT / p) for p in heads},
    )


def verify():
    if status() != json.loads((ROOT / "frozen.json").read_text()):
        raise ValueError("protocol or weights changed")


if __name__ == "__main__":
    result = status()
    with (ROOT / "frozen.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
