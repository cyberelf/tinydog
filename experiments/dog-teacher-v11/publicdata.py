"""Reserve an additional previously unused real-world collection for a frozen run."""

import hashlib
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz?download=1"
N = 889698336
MD5 = "c1bf328257523f7e93244f3c1b160eb4"
PATH = Path("DESED_public_eval.tar.gz")


def fetch():
    tmp = PATH.with_suffix(".incomplete")
    size = 16 * 1024**2

    def part(i):
        left = i * size
        right = min(N, left + size)
        for j in range(6):
            try:
                with requests.get(
                    URL,
                    headers={"Range": f"bytes={left}-{right - 1}"},
                    stream=True,
                    timeout=(20, 85),
                ) as r:
                    if r.status_code == 429:
                        time.sleep(int(r.headers.get("retry-after", 60)))
                        continue
                    r.raise_for_status()
                    assert r.headers["Content-Range"] == f"bytes {left}-{right - 1}/{N}"
                    buf = r.content
                    if len(buf) != right - left:
                        raise ValueError("bytes")
                    return buf
            except (
                requests.RequestException,
                ValueError,
                AssertionError,
                KeyError,
            ) as ex:
                if j == 5:
                    raise
                print(
                    "retry public evaluation archive",
                    i,
                    j,
                    type(ex).__name__,
                    flush=True,
                )
                time.sleep(2**j)
        raise RuntimeError("server busy")

    if not PATH.is_file():
        with ThreadPoolExecutor(3) as pool, tmp.open("wb") as f:
            for i, chunk in enumerate(pool.map(part, range((N + size - 1) // size))):
                f.write(chunk)
                if i % 10 == 0:
                    print("block", i, time.strftime("%T"), flush=True)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != MD5:
                raise ValueError("bad archive")
        tmp.replace(PATH)
    with PATH.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("bad archive")
    return PATH


if __name__ == "__main__":
    src = fetch()
    with src.open("rb") as f:
        print("verified sha256", hashlib.file_digest(f, "sha256").hexdigest())
    with tarfile.open(src, "r|gz") as f:
        files = [m.name for m in f if m.isfile()]
    print(
        "media count",
        sum(n.endswith(".wav") for n in files),
        [k for k in files if k.endswith(".tsv")][:4],
    )
