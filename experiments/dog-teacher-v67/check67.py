"""Recompute dev margins on a label-free copy of the first, frozen acoustic layer."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from learning import save
from run67 import RES, classify, names, prepare

SOURCES = {"voice": "valid", "home": "cal"}
# Generic encoders only. No previous decision or fitted prediction is copied.
FIXED = [
    "pcm.bin",
    "energy.bin",
    "yam.npy",
    "yam.done",
    "yam_emb.npy",
    "asbeats.bin",
    "asit.bin",
    "m2d.bin",
    "cp_atst_rest.bin",
    "cp_passt_rest.bin",
    "ced_time.npy",
    "cp12.bin",
    "de12.bin",
    "as12.bin",
    "mel12.bin",
    "eat13.bin",
    "eat13.npy",
    "aves13.bin",
    "hidden16.npy",
    "wavlm14.bin",
]
for k in ("atst", "passt", "mn10", "mn40", "cp_atst", "cp_passt", "cp_beats"):
    FIXED.extend(k + "." + t for t in ["bin", "npy", "done"])


def isolate(p, tag):
    root = CACHE / tag
    root.mkdir(exist_ok=False)
    manifest = index(p)
    info = {
        "files": [["clip.wav", *f[1:]] for f in manifest["files"]],
        "chunks": manifest["chunks"],
    }
    (root / "manifest.json").write_text(json.dumps(info))
    for k in FIXED:
        src = CACHE / p / k
        if src.is_file():
            (root / k).symlink_to(src.resolve())


def audit(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    f = Path(os.fsdecode(args[0]))
    if (
        f.name
        in (
            "supervision.json",
            "partitions.csv",
            "sources.csv",
            "truth.json",
            "meta.tar.gz",
        )
        or f.suffix in {".tsv", ".csv"}
        and f.parent.name in ["valid", "cal", "test", "fresh"]
    ):
        raise ValueError("reference in audio path: " + str(f))
    if f.parent.parent.name == "cache10" and f.parent.name in (
        "cal",
        "valid",
        "test",
        "fresh",
        "external",
        "public",
        "weak",
        "strong",
        "room",
    ):
        raise ValueError("unisolated inputs: " + str(f))


def verify(branch, assets, v8, device):
    p = SOURCES[branch]
    out = "blind67_" + branch
    isolate(p, out)
    ref = classify(p, branch)
    old = {k: np.load(CACHE / p / (k + ".npy")) for k in names(branch)}
    sys.addaudithook(audit)
    prepare(out, branch, assets, v8, device)
    z = classify(out, branch)
    detail = {}
    for k, v in old.items():
        a = np.load(CACHE / out / (k + ".npy"))
        if v.shape != a.shape or not np.isfinite(a).all():
            raise ValueError(k)
        d = abs(v - a)
        detail[k] = dict(maximum=float(d.max()), mean=float(d.mean()))
        print(k, detail[k], flush=True)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite")
    result = dict(
        maximum=float(abs(z - ref).max()),
        flips=int(((z >= 0) != (ref >= 0)).sum()),
        rows=len(z),
        heads=detail,
    )
    print(branch, result["maximum"], result["flips"], flush=True)
    if result["flips"] or result["maximum"] > 1e-3:
        raise ValueError("replay")
    save(result, RES / (branch + "_replay67.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branch", choices=SOURCES)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    torch.set_num_threads(2)
    verify(a.branch, a.assets, a.v8, a.device)
