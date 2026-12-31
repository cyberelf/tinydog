"""Pinned DCASE Task 4 audio, plus isolated cat meows. Verify published LFS hashes before use."""

import concurrent.futures
import hashlib
import sys
import time
from pathlib import Path

import requests

DC = "https://huggingface.co/datasets/wangxu26/dcase-task4/resolve/7d41ba2b058633b6171e630a52a88755d6dbcd58/dcase2022-task4/"
CAT = "https://huggingface.co/datasets/zeddez/CatMeows/resolve/c01e5e95c4f371bbff458e9d466754c0b80bceb5/dataset.zip"
FILES = {
    "meta": (
        DC + "metadata.tar.gz",
        1104185,
        "ee978a28b1cad2e06e8c99687b0ff181947733dd7702b904bd19b2b2ce963886",
    ),
    "real": (
        DC + "strong_label_real_16k.tar.gz",
        909518586,
        "661d19ce55e2325890879fd286ea9cc90e5ed748ed59aa19b9cbdc4e128c9307",
    ),
    "fresh": (
        DC + "validation_16k.tar.gz",
        269590106,
        "ae370a79e175d36ba5e802d0b7a15c3cf9445848471702466deccebbc66d24bb",
    ),
    "cat": (
        CAT,
        8861099,
        "214000280e6ef33b10e39ef063ccc1f2f83d789ab57f2a5d111da63b06f659ae",
    ),
    "synth": (
        DC + "synth_valid_16k.tar.gz",
        659842714,
        "fe573a1e4f5d423d13fa8e8c5fbf5697150e490b4932fd0ede5bc414cf69502f",
    ),
}


def dst(key):
    return Path(key + ".zip" if key == "cat" else key + ".tar.gz")


def fetch(key):
    url, n, sig = FILES[key]
    path = dst(key)
    part = path.with_suffix(".part")
    for trial in range(5):
        try:
            if path.exists():
                break
            with requests.get(
                url + ("?download=true" if trial % 2 else ""),
                stream=True,
                timeout=(15, 85),
            ) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for j, b in enumerate(r.iter_content(1024**2)):
                        f.write(b)
                        if j % 100 == 0:
                            print(key, j, time.strftime("%T"), flush=True)
            assert part.stat().st_size == n
            part.rename(path)
            break
        except Exception as e:
            print(key, "retry", str(e)[:100], flush=True)
            if trial == 4:
                raise
            time.sleep(2**trial)
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sig
    print(key, "verified", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, sys.argv[1:] or ["meta", "cat", "real", "fresh"]))
