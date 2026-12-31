"""Fetch and verify the optional speech feature extractor, with pinned checksums."""

import argparse
from pathlib import Path

from assets12 import fetch
from speech14 import CHECK, REPO, REV

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models") / "wavlm14")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for name, digest in CHECK.items():
        fetch(
            a.assets / name,
            f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
            digest,
            a.check,
        )
