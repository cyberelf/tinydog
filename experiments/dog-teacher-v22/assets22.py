"""Pinned public self-supervised Dog2vec HuBERT checkpoint."""

from pathlib import Path
import argparse
from assets12 import fetch, digest

ROOT = Path(__file__).resolve().parent
NAME = "dog2vec_130k_9.pt"
URL = "https://zenodo.org/records/15494042/files/" + NAME
SHA256 = "0133d99f2693e1eaa361139f3acd015ac14198451458218b76965f5114bb49a0"


def verify(path):
    if path.stat().st_size != 1135553458 or digest(path) != SHA256:
        raise ValueError("wrong checkpoint")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models/d2v22"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fetch(a.assets / NAME, URL, SHA256, a.check)
    verify(a.assets / NAME)
