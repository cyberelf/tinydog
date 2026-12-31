"""Additional pinned checkpoints. Fetch the referenced tensors only, without remote code."""

import argparse
from pathlib import Path

import animal13 as bio
import eat13 as eat
import residual13 as rir
from assets12 import fetch

ROOT = Path(__file__).resolve().parent
FILES = {
    "eat_large.safetensors": (
        f"https://huggingface.co/{eat.REPO}/resolve/{eat.REV}/model.safetensors",
        eat.SHA,
    ),
    bio.FILE: (
        f"https://huggingface.co/{bio.REPO}/resolve/{bio.REV}/{bio.FILE}",
        bio.SHA,
    ),
    "gtcrn_simple.onnx": (rir.URL, rir.SHA),
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for name, (url, h) in FILES.items():
        fetch(a.assets / name, url, h, a.check)
