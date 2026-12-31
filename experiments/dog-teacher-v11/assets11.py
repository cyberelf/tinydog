"""Download and verify the three additional frozen feature extractors."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(path, expected, check):
    if path.is_file():
        if sha(path) != expected:
            raise ValueError(path)
        print("verified", path.name, flush=True)
        return
    if check:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        with (
            scratch.open("wb") as out,
            requests.get(BASE + path.name, stream=True, timeout=(15, 120)) as response,
        ):
            response.raise_for_status()
            for part in response.iter_content(1 << 20):
                out.write(part)
        if sha(scratch) != expected:
            raise ValueError("weight checksum failed")
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for name, sha256 in json.loads((ROOT / "assets.json").read_text()).items():
        get(a.assets / name, sha256, a.check)
