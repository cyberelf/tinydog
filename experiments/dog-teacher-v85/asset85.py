"""AF-Whisper audio encoder only. Pin NVIDIA sound_tower weights and config."""

import argparse
from pathlib import Path

import assets16
import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("models/af85")
REPO = "nvidia/audio-flamingo-3"
REV = "ee26c58423988d7d7cda7b85dd3ce5d97ee8753d"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/sound_tower/"
FILES = {
    "audio": (
        "model.safetensors",
        1273988176,
        "7350df1dc94c1357dfa88212db4efe99cd3f880799fb176c7084dd186f39b6c8",
    ),
    "config": (
        "config.json",
        1364,
        "08e7d555b5cf305f4a6b6fb56b9d606e2a185499e9d9acbd2abd0bfd460eb32a",
    ),
}


def verify(key, store=STORE):
    name, size, expected = FILES[key]
    src = store / name
    if src.stat().st_size != size or assets16.sha(src) != expected:
        raise ValueError("wrong revision")
    return src


def download(store, workers):
    store.mkdir(exist_ok=True, parents=True)
    dest = store / FILES["config"][0]
    if not dest.exists():
        r = requests.get(BASE + dest.name, timeout=60)
        r.raise_for_status()
        temp = dest.with_suffix(".part")
        temp.write_bytes(r.content)
        if assets16.sha(temp) != FILES["config"][2]:
            raise ValueError("config")
        temp.replace(dest)
    verify("config", store)
    root, files = assets16.BASE, assets16.RELEASES
    try:
        assets16.BASE = BASE
        assets16.RELEASES = FILES
        assets16.download("audio", workers, store)
    finally:
        assets16.BASE = root
        assets16.RELEASES = files
    verify("audio", store)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    download(a.store, a.workers)
