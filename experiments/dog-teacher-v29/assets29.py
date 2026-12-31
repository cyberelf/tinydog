"""Pin Whisper-small and validate the exact safetensors archive before reading any tensors."""

import argparse
from pathlib import Path

import assets16
import requests

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
STORE = Path("models/whisper29")
REPO = "openai/whisper-small"
REV = "973afd24965f72e36ca33b3055d56a652f456b4d"
BASE = "https://huggingface.co/" + REPO + "/resolve/" + REV + "/"
FILES = {
    "network": (
        "model.safetensors",
        966995080,
        "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
    ),
    "config": (
        "config.json",
        1967,
        "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
    ),
    "mel": (
        "preprocessor_config.json",
        184990,
        "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    ),
}


def verify(k):
    n, size, checksum = FILES[k]
    f = STORE / n
    if f.stat().st_size != size or assets16.sha(f) != checksum:
        raise ValueError(n)
    return f


def fetch(k, njobs):
    name = FILES[k][0]
    if not (STORE / name).is_file():
        if k == "network":
            root, known = assets16.BASE, assets16.RELEASES
            try:
                assets16.BASE = BASE
                assets16.RELEASES = FILES
                assets16.download(k, njobs, STORE)
            finally:
                assets16.BASE = root
                assets16.RELEASES = known
        else:
            data = requests.get(BASE + name, timeout=45)
            data.raise_for_status()
            (STORE / name).write_bytes(data.content)
    verify(k)
    print("checked", k, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    for k in ("config", "mel", "network"):
        if a.check:
            verify(k)
        else:
            fetch(k, a.workers)
