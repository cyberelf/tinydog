"""Retrieve only the annotated play sessions, timing labels and accompanying notes."""

from pathlib import Path
from urllib.parse import quote
import argparse
import hashlib
import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
HOME = Path("play19")
ID = 23806945
FILES = {
    "annotations": ("04 Annotations.zip", 123181, "d6905fd9a6db21afa96b91a3d58a311d"),
    "audio": (
        "03 Play session recordings.zip",
        376734434,
        "655f4ea80ebdc1c2cd5ac0c7eee4b5d3",
    ),
    "metadata": ("05 Metadata.csv", 7555, "21081dc58e2d158512462b768ec0b2e7"),
    "notes": ("07 Readme.txt", 7855, "6b4e5ef1655379419db3ac5448d61687"),
}


def valid(p, n, md5):
    if not p.is_file() or p.stat().st_size != n:
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest() == md5


def checked(k):
    f, n, h = FILES[k]
    p = HOME / f
    if not valid(p, n, h):
        raise ValueError("missing or incorrect " + k)
    return p


def retrieve(k, method="record"):
    f, n, h = FILES[k]
    HOME.mkdir(exist_ok=True)
    dest = HOME / f
    if valid(dest, n, h):
        return dest
    url = f"https://zenodo.org/records/{ID}/files/{quote(f)}"
    if method == "api":
        url = f"https://zenodo.org/api/records/{ID}/files/{quote(f)}/content"
    if method == "download":
        url += "?download=1"
    part = dest.with_suffix(".part")
    pos = part.stat().st_size if part.exists() else 0
    if pos > n:
        raise ValueError("incorrect partial file")
    if pos < n:
        with requests.get(
            url,
            stream=True,
            timeout=(20, 150),
            headers={"Range": f"bytes={pos}-"} if pos else {},
        ) as r:
            print(
                k,
                r.status_code,
                r.headers.get("Retry-After"),
                r.headers.get("Content-Length"),
                flush=True,
            )
            r.raise_for_status()
            if r.status_code == 206:
                if r.headers["Content-Range"] != f"bytes {pos}-{n - 1}/{n}":
                    raise ValueError("bad range")
            else:
                pos = 0
            with part.open("ab" if pos else "wb") as out:
                for block in r.iter_content(2**20):
                    out.write(block)
                    if out.tell() // (2**20) % 32 == 0:
                        print(k, out.tell(), n, flush=True)
    if not valid(part, n, h):
        raise ValueError("download checksum mismatch")
    part.replace(dest)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=FILES)
    ap.add_argument("--method", choices=["record", "download", "api"], default="record")
    a = ap.parse_args()
    for key in a.keys:
        print(retrieve(key, a.method), flush=True)
