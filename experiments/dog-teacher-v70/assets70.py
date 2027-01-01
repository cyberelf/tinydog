"""Audio-WestlakeU ATST-SED stage 2 without external SED data."""

import argparse
import hashlib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
FILE = "stage_2_wo_external.ckpt"
DRIVE = "1yMv05N0Nz5mSzlQ4YBb_sqOjazPbPDhw"
URL = f"https://drive.usercontent.google.com/download?id={DRIVE}&export=download&confirm=t"
SIZE = 1387316118
DIGEST = "f24feeb13638e9244030e0f4255a00cc8128cbcabc7d488ef94b106f5516f4dd"


def verify(f):
    if f.stat().st_size != SIZE:
        raise ValueError("incomplete file")
    with f.open("rb") as b:
        digest = hashlib.file_digest(b, "sha256").hexdigest()
    if DIGEST is None:
        print(digest, flush=True)
    elif digest != DIGEST:
        raise ValueError("wrong digest")
    return digest


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / FILE
    if f.is_file():
        return verify(f)
    tmp = f.with_suffix(".part")
    errors = 0
    while True:
        n = tmp.stat().st_size if tmp.exists() else 0
        if n == SIZE:
            break
        if n > SIZE:
            raise ValueError("bad file size")
        end = min(n + 96 * 1024**2, SIZE) - 1
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={n}-{end}"},
                stream=True,
                timeout=(18, 160),
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {n}-{end}/{SIZE}"
                ):
                    raise ValueError("range")
                with tmp.open("ab") as w:
                    for data in r.iter_content(1 << 20):
                        w.write(data)
            print(str(end + 1) + "/" + str(SIZE), flush=True)
            errors = 0
        except requests.RequestException as e:
            errors += 1
            print(type(e).__name__, flush=True)
            if errors > 4:
                raise
    result = verify(tmp)
    tmp.replace(f)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("models/atst70"))
    fetch(ap.parse_args().folder)
