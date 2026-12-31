"""Pinned domestic sound-training archives. Never request the evaluation split."""

import argparse
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODEL = ROOT / "models"
BASE = "https://huggingface.co/datasets/wangxu26/dcase-task4/resolve/7d41ba2b058633b6171e630a52a88755d6dbcd58/dcase2022-task4/"
RELEASES = {
    "desedsynth": (
        "synth_train_16k.tar.gz",
        5268009408,
        "fd0537c89458acaf240ed9a18ceddc65785c180d25252b637e42b4b418c9c5ff",
    ),
}
PART = 6 * 1024**2
local = threading.local()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_slice(k, i):
    name, size, _ = RELEASES[k]
    start = PART * i
    end = min(start + PART, size) - 1
    if not hasattr(local, "http"):
        local.http = requests.Session()
    for attempt in range(9):
        try:
            url = BASE + name + ("?download=true" if attempt % 2 else "")
            with local.http.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(15, 120),
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise ValueError("range request failed")
                body = r.content
                if len(body) != end - start + 1:
                    raise ValueError("partial response")
                return body
        except (requests.RequestException, ValueError) as e:
            if attempt == 8:
                raise
            if attempt in (1, 5):
                print("retry", k, i, attempt, type(e).__name__, flush=True)
            time.sleep(2 + attempt * 2)


def download(k, workers):
    name, size, expected = RELEASES[k]
    path = Path(name)
    if path.is_file():
        if sha(path) != expected:
            raise ValueError("invalid archive")
        return
    n = (size + PART - 1) // PART
    partial = path.with_suffix(".partial")
    begin = partial.stat().st_size // PART if partial.exists() else 0
    if begin > n:
        raise ValueError("wrong partial")
    with partial.open("ab") as stream, ThreadPoolExecutor(workers) as pool:
        stream.truncate(begin * PART)
        buf = {}
        for i in range(begin, n):
            for j in range(i, min(n, i + workers * 2)):
                if j not in buf:
                    buf[j] = pool.submit(fetch_slice, k, j)
            body = buf.pop(i).result()
            stream.write(body)
            if not i % 25 or i + 1 == n:
                print(k, i + 1, n, time.strftime("%T"), flush=True)
    if partial.stat().st_size != size or sha(partial) != expected:
        raise ValueError("digest does not match release")
    partial.replace(path)
    print(name, "verified", expected, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(RELEASES))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for k in a.names:
        download(k, a.workers)
