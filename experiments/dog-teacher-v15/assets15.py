"""Fetch or verify the Perch feature extractor. No code is downloaded or executed."""

import argparse
from pathlib import Path

from assets12 import fetch
from bio15 import FILE, SHA, URL

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fetch(a.assets / FILE, URL, SHA, a.check)
