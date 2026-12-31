"""Pinned pure-data MLX tensors and tokenizer. Never execute a remote model implementation."""

import argparse
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
REPO = "giangndm/qwen2.5-omni-7b-mlx-4bit"
REV = "cc80234b9ea0dc4461ad15a4c45e76d85b703b03"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
RELEASES = {
    "config": (
        "config.json",
        16181,
        "fe6f2c6c36c9cc832104df9cfe2f4a1e5d3d7b92c8e118f8c089364d148f837e",
    ),
    "model": (
        "model.safetensors",
        4652749012,
        "dd73a1681de32cf91ced82166583617635f12d1e55da068dbaf3962764ffac35",
    ),
    "tokenizer": (
        "tokenizer.json",
        11421870,
        "8441917e39ae0244e06d704b95b3124795cec478e297f9afac39ba670d7e9d99",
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


def download(k, workers, assets):
    name, size, expected = RELEASES[k]
    assets.mkdir(parents=True, exist_ok=True)
    path = assets / name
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
    ap.add_argument("--assets", type=Path, default=Path("models/omni16"))
    a = ap.parse_args()
    for k in a.names:
        download(k, a.workers, a.assets)
