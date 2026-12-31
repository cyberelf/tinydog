"""Rebuild the V11 candidates and operating points in a fresh copy of this directory.

Does not read reference data for fresh or test. Historical multi-model scores
needed by the optional fusion branch are produced by baselines.py separately.
"""

import argparse
from pathlib import Path

import torch
from apply11 import features, predict
from cache11 import CACHE, make_pcm
from combine11 import calibrate
from dense11 import config
from dense11 import fit as dense
from encode11 import compute_all
from gate11 import main as file_scores
from learning import ROOT, fit
from prepare11 import DEV, label
from scene11 import fit as scene
from selection11 import ROOM, development
from shared11 import run as shared

BASIC = ["basic", "compact"]
EXT = BASIC + ["additional"]


def setup(opt, parts):
    for p in parts:
        if not (CACHE / p / "manifest.json").exists() and p not in ("weak", "extra"):
            make_pcm(p)
        if p in DEV:
            label(p)
        compute_all(p, opt.v8, opt.device, opt.assets)
        features(p, ["instant", *EXT])


def candidates(opt):
    for name, cols, parts, mode in [
        ("tag_strong", ["instant", "compact", "additional"], ["strong"], "broad"),
        ("context_room", BASIC, ["room"], "broad"),
        ("extend_room", EXT, ["room"], "broad"),
        ("context_strong", BASIC, ["strong"], "broad"),
        ("extend_strong", EXT, ["strong"], "broad"),
        ("context_extra", BASIC, ["room", "extra"], "full"),
        ("balanced_room", ["instant"], ["room", "extra"], "full"),
        ("full_conditional", EXT, ["room"], "conditional"),
        ("full_near", EXT, ["room"], "near"),
    ]:
        fit(
            dict(
                parts=parts,
                dev="valid" if "strong" in parts else "cal",
                name=name,
                cols=cols,
                mode=mode,
            )
        )
    for name in ("full", "mobile"):
        scene(name)
    for k in ROOM:
        predict("weak", k, opt.device, opt.v10)
    file_scores()
    development()
    dense(config("strong", "bare"), "cpu")
    dense(dict(config("strong", "all"), batch=48), opt.device)
    predict("valid", "peak_strong", opt.device, opt.v10)
    calibrate(
        "valid",
        "mix_valid",
        [
            "tag_strong",
            "context_strong",
            "extend_strong",
            "dense_strong_bare",
            "dense_strong_all",
            "peak_strong",
        ],
    )
    shared(
        dict(
            name="unified", parts=["room", "strong"], dev="cal", cols=EXT, mode="broad"
        )
    )
    shared(
        dict(
            name="unified_extra",
            parts=["room", "strong", "extra"],
            dev="cal",
            cols=BASIC,
            mode="full",
        )
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["features", "train", "heldout_audio"])
    arg.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    arg.add_argument("--assets", type=Path, default=ROOT / "assets")
    for k in [8, 10]:
        arg.add_argument(
            "--v" + str(k), type=Path, default=ROOT.parent / f"dog-teacher-v{k}"
        )
    opt = arg.parse_args()
    if opt.stage != "heldout_audio" and (ROOT / "frozen.json").exists():
        raise RuntimeError("Train in an empty copy, keeping the archived run intact.")
    torch.set_num_threads(2)
    for sub in ["models", "results"]:
        (ROOT / sub).mkdir(exist_ok=True)
    if opt.stage == "features":
        setup(opt, DEV)
    elif opt.stage == "train":
        candidates(opt)
    else:
        setup(opt, ["fresh", "test"])
