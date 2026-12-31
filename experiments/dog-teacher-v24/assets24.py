"""Pin the canine sequences and metadata. Do not fetch the separate individual units."""

import argparse
from pathlib import Path

import assets16

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("real24")
REPO = "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset"
REV = "39195df8ac43a69aa741e8b05d94c1449f5ab325"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
FILES = {
    "metadata": (
        "barkunit_metadata.tsv",
        30919547,
        "5ca7ff2e0f88a7b4de5c6c6703526a5cdea46b4bdac115520517bfd85a98e4bb",
    ),
    "sequences": (
        "shards/audio_barkseqs_all.tar",
        2447953920,
        "bfd650a3c13583ace86cc40a5be17b6008aea64fc0131fa6861da06829be0ffc",
    ),
}


def checked(k):
    name, size, expected = FILES[k]
    path = STORE / name
    if path.stat().st_size != size or assets16.sha(path) != expected:
        raise ValueError("wrong " + k)
    return path


def fetch(k, workers):
    (STORE / FILES[k][0]).parent.mkdir(parents=True, exist_ok=True)
    root, known = assets16.BASE, assets16.RELEASES
    try:
        assets16.BASE = BASE
        assets16.RELEASES = FILES
        assets16.download(k, workers, STORE)
    finally:
        assets16.BASE, assets16.RELEASES = root, known


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", choices=FILES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for k in a.items:
        if a.check:
            checked(k)
        else:
            fetch(k, a.workers)
