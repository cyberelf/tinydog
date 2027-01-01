"""Keep DataSED annotation tables first. Fetch only explicitly selected event recordings."""

import copy
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
STORE = Path("data71")
NAME = "DataSED - Dataset for Sound Event Detection of environmental noise.zip"
URL = "https://zenodo.org/api/records/15346092/files/" + quote(NAME) + "/content"
SIZE = 4510378259
LENGTH = 119329
DIGEST = "89be113223db1f3ad9f6097c5c9a3dcc8e2313ab565f892da80ef97ff084c794"


class Slice(io.BytesIO):
    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def tell(self):
        return super().tell() + self.start

    def seek(self, n, w=0):
        return super().seek(n - self.start if w == 0 else n, w) + self.start


def fetch(start, end):
    if not 0 <= start < end <= SIZE:
        raise ValueError("range")
    for i in range(4):
        try:
            with requests.get(
                URL,
                stream=True,
                headers={
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
                timeout=(20, 150),
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    raise ValueError("wrong response")
                b = r.content
                if len(b) != end - start:
                    raise ValueError("short")
                return b
        except requests.RequestException as e:
            if i == 3 or (
                e.response is not None and e.response.status_code in (403, 429)
            ):
                raise


def directory():
    path = STORE / "directory.bin"
    if not path.exists():
        STORE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(SIZE - LENGTH, SIZE))
    body = path.read_bytes()[-LENGTH:]
    if hashlib.sha256(body).hexdigest() != DIGEST:
        raise ValueError("unverified directory")
    with zipfile.ZipFile(Slice(body, SIZE - LENGTH)) as z:
        rows = z.infolist()
    if len(rows) != 722:
        raise ValueError("unexpected directory")
    return {
        Path(x.filename).name: (x, y)
        for x, y in zip(
            rows, [a.header_offset for a in rows[1:]] + [SIZE - LENGTH], strict=True
        )
        if not x.is_dir()
    }


def extract(rows, names):
    a = min(rows[k][0].header_offset for k in names)
    b = max(rows[k][1] for k in names)
    actual = {k for k, (x, _) in rows.items() if a <= x.header_offset < b}
    if actual != set(names):
        raise ValueError("unselected member")
    data = fetch(a, b)
    with zipfile.ZipFile(
        Slice((STORE / "directory.bin").read_bytes()[-LENGTH:], SIZE - LENGTH)
    ) as z:
        z.fp = Slice(data, a)
        for k in names:
            info = copy.copy(rows[k][0])
            content = z.read(info)
            if len(content) != info.file_size:
                raise ValueError("size")
            yield k, content


def tables():
    rows = directory()
    names = [k for k in rows if k.endswith(".csv")]
    if len(names) != 2:
        raise ValueError("metadata")
    for name, buf in extract(rows, names):
        (STORE / name).write_bytes(buf)
        print(name, len(buf), hashlib.sha256(buf).hexdigest(), flush=True)


if __name__ == "__main__":
    tables()
