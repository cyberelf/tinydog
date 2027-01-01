"""Verify clip size and CRC against the original multipart ZIP directory."""

import struct
import zipfile

import requests
from choose90 import digest, save
from fsd90 import LOCAL, RES

NAME = "FSD50K.dev_audio.zip"
SIZE = 2306663327


def fetch(i, k):
    if not 0 <= i <= k < SIZE or k - i >= 10000000:
        raise ValueError("invalid range")
    urls = [
        f"https://zenodo.org/records/4060432/files/{NAME}?download=1",
        f"https://zenodo.org/api/records/4060432/files/{NAME}/content",
    ]
    for u in urls:
        try:
            with requests.get(
                u,
                headers={"Range": f"bytes={i}-{k}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=28,
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {i}-{k}/{SIZE}"
                ):
                    raise ValueError("status or range")
                b = r.content
                if len(b) != k - i + 1:
                    raise ValueError("truncated")
                return b
        except (ValueError, requests.RequestException) as e:
            print(type(e).__name__, str(e)[:43], flush=True)
    raise RuntimeError("metadata range unavailable")


def manifest():
    dest = LOCAL / "directory.zip"
    if not dest.is_file():
        tail = fetch(SIZE - 22, SIZE - 1)
        sig, disk, first, n, m, length, begin, comment = struct.unpack("<4s4H2IH", tail)
        if (
            sig != b"PK\x05\x06"
            or disk != first
            or disk != 5
            or n != m
            or comment != 0
            or SIZE - length - begin not in (22, 98)
        ):
            raise ValueError("central directory layout")
        print(disk, n, length, begin, flush=True)
        # This distribution stores a 76-byte ZIP64 locator and end record before the legacy tail.
        data = fetch(begin, begin + length - 1)
        if not data.startswith(b"PK\x01\x02"):
            raise ValueError("metadata offset")
        # Relocate only the central directory in a private, metadata-only file.
        flat = struct.pack("<4s4H2IH", sig, 0, 0, n, m, length, 0, comment)
        dest.write_bytes(data + flat)
    with zipfile.ZipFile(dest) as f:
        table = {
            v.filename.split("/")[-1]: [v.file_size, v.CRC]
            for v in f.infolist()
            if v.filename.endswith(".wav")
        }
    if len(table) != 40966:
        raise ValueError("wrong number of clips")
    save(RES / "directory90.json", dict(count=len(table), digest=digest(table)))
    return table


if __name__ == "__main__":
    print(len(manifest()))
