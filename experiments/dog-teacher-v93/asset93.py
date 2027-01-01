"""Pin the standalone PE-A-Frame weights and tokenizer without executing repository code."""

import argparse
from pathlib import Path

import assets16
import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("models/pe93")
REPO = "facebook/pe-a-frame-large"
REV = "d7fd29e06effc0fe5630de3b6e4ca784876a1a16"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
WEIGHTS = (
    "model.safetensors",
    5826331720,
    "779eb2e645bc986a3899d7b6195cd12b42ce57c0eb27b87494e336df746438db",
)
META = {
    "config.json": (
        3811,
        "5ec0a11bae3125281eb6d8ec3d3559f311ebbfb285764ca321b5ab7720a710a0",
    ),
    "preprocessor_config.json": (
        225,
        "0ee55f8b2de0849b9fdebdc96486fcbb12eafe8e63d688f3a307a24048d80efa",
    ),
    "processor_config.json": (
        338,
        "9bf1e54b150eca3ff5301a6b9896395043906766f5fdeb04c6fc7ceb1c4f5150",
    ),
    "special_tokens_map.json": (
        694,
        "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
    ),
    "tokenizer.json": (
        3583119,
        "43e9ea931bb0f359d16d0e435c26abbebd9a42a7298270b8ab7e5c9fa1be1dcb",
    ),
    "tokenizer_config.json": (
        429,
        "c16e13355ed389742590152634aa4923a6bc6cd180958d73ed43283fa1f0e8a2",
    ),
}


def check(root=STORE):
    for n, (size, sha) in {**META, WEIGHTS[0]: WEIGHTS[1:]}.items():
        f = root / n
        if f.stat().st_size != size or assets16.sha(f) != sha:
            raise ValueError(n)
    return root / WEIGHTS[0]


def fetch(workers):
    STORE.mkdir(exist_ok=True, parents=True)
    for n, (size, sha) in META.items():
        f = STORE / n
        if not f.exists():
            r = requests.get(BASE + n, timeout=120)
            r.raise_for_status()
            tmp = f.with_suffix(".part")
            tmp.write_bytes(r.content)
            if tmp.stat().st_size != size or assets16.sha(tmp) != sha:
                raise ValueError(n)
            tmp.replace(f)
    old = assets16.BASE, assets16.RELEASES
    try:
        assets16.BASE = BASE
        assets16.RELEASES = {"frame": WEIGHTS}
        assets16.download("frame", workers, STORE)
    finally:
        assets16.BASE, assets16.RELEASES = old
    check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    fetch(a.workers)
