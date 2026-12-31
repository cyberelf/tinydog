"""EfficientSED inference weights and class order, pinned to the ONNX export."""

from pathlib import Path
import argparse
from assets12 import fetch

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
BASE = "https://huggingface.co/Abhinavbilla/efficientsed-fmn10-tf256-onnx/resolve/9f91b4e82dfef2e9908a433e8c2cefb77d95c363/"
NET = "efficientsed_fmn10_tf256.onnx"
ASSETS = {
    NET: "109c26bab55dc45779250b0e2a02610d3c9cf6aad2e0a3791faad5eaa27b11f3",
    "labels.json": "c52b619fa6181103e20f2751af1d5c63861a1433f8e303a5ff4b04bf2df30f85",
}


def verify(path, check=True):
    for f, h in ASSETS.items():
        fetch(path / f, BASE + f, h, check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models/eff18"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    verify(a.assets, a.check)
