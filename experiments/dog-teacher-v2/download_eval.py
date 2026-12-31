"""Fetch DESED public evaluation 2021. No labels are read at download time."""

import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz?download=1"
N = 889698336
STEP = 16 * 1024**2
MD5 = "c1bf328257523f7e93244f3c1b160eb4"
TARGET = Path("DESED_public_eval.tar.gz")


def segment(i):
    p = Path(f"desed.part{i:03}")
    start = i * STEP
    end = min(N, start + STEP)
    if p.exists() and p.stat().st_size == end - start:
        return p
    for attempt in range(7):
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={start}-{end - 1}"},
                timeout=(15, 120),
                stream=True,
            ) as r:
                r.raise_for_status()
                assert (
                    r.status_code == 206
                    and r.headers["Content-Range"] == f"bytes {start}-{end - 1}/{N}"
                ), (r.status_code, r.headers.get("Content-Range"))
                with p.open("wb") as f:
                    for x in r.iter_content(1024 * 256):
                        f.write(x)
            assert p.stat().st_size == end - start
            print(i, time.strftime("%T"), flush=True)
            return p
        except Exception as err:
            print("retry", i, str(err)[:100], flush=True)
            if attempt == 6:
                raise
            time.sleep(min(30, 2 ** (attempt + 1)))


def main():
    if not TARGET.exists():
        with ThreadPoolExecutor(5) as pool:
            chunks = list(pool.map(segment, range((N + STEP - 1) // STEP)))
        with TARGET.open("wb") as w:
            for a in chunks:
                with a.open("rb") as f:
                    shutil.copyfileobj(f, w)
    with TARGET.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == MD5
    print("archive verified")


if __name__ == "__main__":
    main()
