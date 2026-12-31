"""Optional parallel retrieval of the pinned public archives. Verify full SHA256 before renaming."""

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from newdata import FILES, dst, fetch

local = threading.local()
size = 8 * 2**20


def get(task):
    key, i = task
    url, n, _ = FILES[key]
    a = i * size
    b = min(n - 1, a + size - 1)
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for j in range(6):
        try:
            with local.session.get(
                url + ("?download=true" if j % 2 else ""),
                headers={"Range": f"bytes={a}-{b}"},
                stream=True,
                timeout=(18, 60),
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {a}-{b}/{n}"
                ):
                    raise ValueError("range unsupported")
                w = r.content
                assert len(w) == b - a + 1
                return w
        except Exception as e:
            if j == 5:
                raise
            print("retry", key, i, type(e).__name__, flush=True)
            time.sleep(j + 1)


def run(k):
    if dst(k).is_file():
        return fetch(k)
    _, n, expected = FILES[k]
    path = dst(k).with_suffix(".partial")
    with ThreadPoolExecutor(12) as pool, path.open("wb") as f:
        h = hashlib.sha256()
        for i, w in enumerate(
            pool.map(get, [(k, j) for j in range((n + size - 1) // size)])
        ):
            f.write(w)
            h.update(w)
            if i % 12 == 0:
                print(k, i, time.strftime("%T"), flush=True)
    assert h.hexdigest() == expected
    path.replace(dst(k))
    print("verified", k, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    for k in ("real", "fresh"):
        run(k)
