"""Fetch only required Barkopedia files at the pinned revision, with SHA-256 verification."""

import csv
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

BASE = "https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection/resolve/23c53b3256a08933cb8a4f82a045d7dd19f83ccb/"
local = threading.local()


def fetch(row):
    p = Path(row["path"])
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(p)
    if p.exists():
        if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"unexpected file {p}")
        return
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(6):
        try:
            response = local.session.get(BASE + quote(str(p)), timeout=(15, 60))
            if response.status_code == 429:
                time.sleep(float(response.headers.get("retry-after", "60")) + 2)
                continue
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != row["sha256"]:
                raise ValueError(p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(response.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(2 + attempt)
    raise RuntimeError(f"download failed for {p}")


if __name__ == "__main__":
    with (Path(__file__).resolve().parent.parent / "results/sources.csv").open() as f:
        manifest = list(csv.DictReader(f))
    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(fetch, manifest), 1):
            if i % 200 == 0 or i == len(manifest):
                print(i, "verified", flush=True)
