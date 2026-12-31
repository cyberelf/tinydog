"""Download or verify additional V12 weights. Does not load model code from the internet."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

ROOT = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path, url, checksum, check=False):
    if path.is_file():
        if digest(path) != checksum:
            raise ValueError("wrong SHA256: " + str(path))
        print("verified", path.name, flush=True)
        return
    if check:
        raise FileNotFoundError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as t:
        part = Path(t.name)
    try:
        with (
            part.open("wb") as out,
            requests.get(url, stream=True, timeout=(15, 180)) as r,
        ):
            r.raise_for_status()
            for buf in r.iter_content(2**20):
                out.write(buf)
        if digest(part) != checksum:
            raise ValueError(f"wrong SHA256: {url}")
        part.replace(path)
        print("saved", path.name, flush=True)
    finally:
        part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--training", action="store_true", help="include optional text-query encoder"
    )
    a = ap.parse_args()
    for name, obj in json.loads((ROOT / "assets12.json").read_text()).items():
        if a.training or not name.startswith("clap"):
            fetch(a.assets / name, obj["url"], obj["sha256"], a.check)


if __name__ == "__main__":
    main()
