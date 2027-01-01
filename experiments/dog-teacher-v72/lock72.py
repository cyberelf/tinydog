"""Repeat a pre-existing historical benchmark with fixed V67/V68 home decisions."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import run67
import run68
import torch
from cache11 import CACHE, index
from check67 import audit, isolate
from fit12 import boundaries
from model68 import parameters

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TAG = "anonymous72"
RAW = "public"
LOCK = RES / "protocol72.json"
SEALED = RES / "predictions72.json"
PRIVATE = Path("local72")
SCORES = PRIVATE / "predictions.npz"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def create(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def protocol():
    # Lock decisions, choices, calibration and code. Predictions get a separate digest.
    code = {}
    for i in (
        6,
        8,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        20,
        27,
        28,
        29,
        31,
        33,
        34,
        36,
        39,
        41,
        67,
        68,
        72,
    ):
        root = next(
            (
                r
                for r in [ROOT.parent / f"v{i}", ROOT.parent / f"dog-teacher-v{i}"]
                if r.is_dir()
            ),
            None,
        )
        if root is not None:
            for p in sorted(root.glob("*.py")):
                if i == 72 and p.name != "lock72.py":
                    continue
                code[f"{i}/{p.name}"] = sha(p)
    return dict(
        repeat="V2 DESED public evaluation",
        primary="home68",
        control="home67",
        grid="1s / 0.5s, positive duration overlap",
        cut=0,
        known_pretrain="also report without known prior exposure",
        selection="No tuning or fitting on these recordings for the historical comparison",
        code=digest(code),
        manifest=digest(index(RAW)),
        rules={
            "home67": digest(run67.rules("home")),
            "home68": digest(parameters("home")),
        },
        parts={"home67": run67.names("home"), "home68": run68.names("home")},
    )


def start():
    create(LOCK, dict(time=datetime.now(timezone.utc).isoformat(), protocol=protocol()))
    print("locked", sha(LOCK), flush=True)


def verify():
    if json.loads(LOCK.read_text())["protocol"] != protocol():
        raise ValueError("changed specification")


def forbid(event, args):
    audit(event, args)
    if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)):
        f = Path(os.fsdecode(args[0]))
        if f.name in (
            "DESED_public_eval.tar.gz",
            "sources.json",
            "answers.npz",
        ) or f.suffix in (".tsv", ".csv"):
            raise ValueError("possible supervision access " + f.name)


def predict(assets, v8, device):
    verify()
    if SEALED.exists() or SCORES.exists():
        raise FileExistsError("already scored")
    root = CACHE / TAG
    if not root.exists():
        isolate(RAW, TAG)
    expected = index(RAW)
    expected["files"] = [["clip.wav", *f[1:]] for f in expected["files"]]
    if expected != index(TAG):
        raise ValueError("unfiltered metadata")
    sys.addaudithook(forbid)
    print("preparing", len(expected["files"]), flush=True)
    run68.prepare(TAG, "home", assets, v8, device)
    predictions = {
        "home67": run67.classify(TAG, "home"),
        "home68": run68.classify(TAG, "home"),
    }
    g, st = boundaries(TAG)
    if len(st) != 692 or any(
        v.shape != g.shape or not np.isfinite(v).all() for v in predictions.values()
    ):
        raise ValueError("windows")
    PRIVATE.mkdir(exist_ok=True)
    with SCORES.open("xb") as f:
        np.savez(f, lock=sha(LOCK), **predictions)
    info = dict(
        time=datetime.now(timezone.utc).isoformat(),
        files=len(st),
        windows=len(g),
        lock=sha(LOCK),
        scores=sha(SCORES),
        decisions={
            k: hashlib.sha256((v >= 0).tobytes()).hexdigest()
            for k, v in predictions.items()
        },
    )
    create(SEALED, info)
    print(info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["lock", "predict"])
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.step == "lock":
        start()
    else:
        predict(a.assets, a.v8, a.device)
