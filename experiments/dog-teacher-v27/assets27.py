"""Retrieve only Google's YFCC100M MixIT inference checkpoint and licence."""

import argparse
import base64
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

STORE = Path("models/mix27")
ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
BASE = "https://storage.googleapis.com/gresearch/sound_separation/yfcc100m_mixit_model_checkpoint/"
CKPT = "model.ckpt-3547330"
FILES = {
    "LICENSE": (11358, "O4Pvljh/FGVfyFTdw8a9Vw==", 1618520020967321),
    "README": (262, "Rm9/fLcyHS5NvufNJVAV1w==", 1618520020802142),
    "inference.meta": (2664807, "t8L/eveDqfejHnD3QGoxeA==", 1618520023419771),
    CKPT + ".data-00000-of-00001": (
        108779548,
        "s4ec2NzfSpDmlXtNzsPZaA==",
        1618520022860647,
    ),
    CKPT + ".index": (16823, "lfwophlUnQTqTXe+Vp1H4A==", 1618520023042584),
}
SHA = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "README": "ba544d6357b06947b31a97f7c7f80b3048b2b11420b7d9ab49478a47b78a0b00",
    "inference.meta": "02a84d54275b9d8d9533a7ebe51dfcd4dfb0707e0404835187002c3bb31e704d",
    "model.ckpt-3547330.data-00000-of-00001": "a22a5b50ebe17839dcdb769159b349a83638edec9818f406ad143a6e98d5898d",
    "model.ckpt-3547330.index": "6e03079c149e68f80ac247551f4f10414a0b2443579d2ca3dd4557147a53bf15",
}
BLOCK = 6 * 1024**2


def valid(p, k):
    n, d, _ = FILES[k]
    if not p.is_file() or p.stat().st_size != n:
        return False
    with p.open("rb") as f:
        if hashlib.file_digest(f, "md5").digest() != base64.b64decode(d):
            return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA[k]


def download(job):
    k, start = job
    size, _d, generation = FILES[k]
    end = min(size, start + BLOCK) - 1
    path = STORE / (k + f".{start}.part")
    if path.exists() and path.stat().st_size == end - start + 1:
        return path
    for attempt in range(7):
        try:
            url = BASE + k + (f"?generation={generation}" if attempt % 2 == 0 else "")
            headers = {"Range": f"bytes={start}-{end}"} if size > BLOCK else {}
            with requests.get(url, headers=headers, timeout=(15, 70)) as r:
                r.raise_for_status()
                body = r.content
                if len(body) != end - start + 1 or (
                    size > BLOCK
                    and r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise ValueError(
                        (k, r.status_code, len(body), r.headers.get("Content-Range"))
                    )
                path.write_bytes(body)
                return path
        except (requests.RequestException, ValueError) as exc:
            print("retry", k, start, attempt, type(exc).__name__, flush=True)
            if attempt == 6:
                raise
            time.sleep(1 + attempt)


def fetch(k, workers):
    dst = STORE / k
    if not valid(dst, k):
        tmp = dst.with_suffix(dst.suffix + ".partial")
        jobs = [(k, i) for i in range(0, FILES[k][0], BLOCK)]
        with ThreadPoolExecutor(workers) as pool:
            files = list(pool.map(download, jobs))
        with tmp.open("wb") as f:
            for sub in files:
                f.write(sub.read_bytes())
        for sub in files:
            sub.unlink()
        if not valid(tmp, k):
            raise ValueError("artifact not verified")
        tmp.replace(dst)
    with dst.open("rb") as f:
        print(k, hashlib.file_digest(f, "sha256").hexdigest(), flush=True)


def verify():
    for k in FILES:
        if not valid(STORE / k, k):
            raise ValueError(k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    STORE.mkdir(exist_ok=True, parents=True)
    for k in FILES:
        fetch(k, args.workers)
