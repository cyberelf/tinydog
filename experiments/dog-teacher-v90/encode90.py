"""Extract training views with the same pretrained sound encoders used for new input."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from apply11 import features
from audit90 import PART
from cache11 import CACHE, compute, network
from encode11 import compute_all
from fit12 import boundaries, feature
from fsd90 import RES
from run13 import audio


def extract(p, assets, v8, device, fields):
    root = CACHE / p
    g, st = boundaries(p)
    if len(st) != json.loads((RES / "selection90.json").read_text())["total"]:
        raise ValueError("input order")
    for mode in fields:
        if mode == "yam":
            if not (root / "yam.done").exists():
                compute(p, "yam", network("yam", v8, device), 14)
            keys = ["yam", "yam_emb"]
        elif mode == "bio":
            audio(p, {"eat13_scene", "aves13_scene"}, assets, device)
            keys = ["eat13_scene", "aves13_scene", "eat13_local", "aves13_local"]
        elif mode == "ced":
            from ced11 import CED
            from ced11 import extract as encode

            if not (root / "ced_time.npy").is_file():
                encode(CED(assets, device), p, ["time"])
            feature(p, "cedscene12")
            keys = ["ced_time", "cedscene12"]
        elif mode == "wide":
            compute_all(p, v8, device, assets)
            features(p, ["basic", "compact", "additional"])
            feature(p, "scene12")
            keys = ["basic", "scene12", "additional", "compact"]
        else:
            raise ValueError("unknown")
        for key in keys:
            a = np.load(root / (key + ".npy"), mmap_mode="r")
            size = len(st) if key.endswith(("scene", "scene12")) else len(g)
            if len(a) != size or not np.isfinite(a).all():
                raise ValueError((key, a.shape, size))
            print(key, a.shape, flush=True)
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fields", nargs="+", choices=["yam", "ced", "bio", "wide"])
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    ap.add_argument("--v8", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    extract(PART, a.assets, a.v8, a.device, a.fields)
