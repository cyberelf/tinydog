"""Download independent one-second evaluation files by fixed public split. Kept outside all development steps."""

import concurrent.futures
import csv
import hashlib
import threading
import time
from pathlib import Path

import requests

from data import R

REV = "afa083aebe08dedac082ecbce2813d9d4dec52cf"
DB = "rmarcosg/bark-detection"
local = threading.local()


def download(name):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    # Inference sees a content-neutral identifier, never a class or a path containing a class.
    token = hashlib.sha256((REV + name).encode()).hexdigest()[:24]
    dest = Path("clips") / (token + ".wav")
    for trial in range(6):
        try:
            if not dest.exists():
                r = local.s.get(
                    "https://huggingface.co/datasets/"
                    + DB
                    + "/resolve/"
                    + REV
                    + "/"
                    + name,
                    timeout=(12, 55),
                )
                r.raise_for_status()
                assert r.content[:4] == b"RIFF"
                dest.write_bytes(r.content)
            return {
                "token": token,
                "source": name,
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            }
        except Exception:
            if trial == 5:
                raise
            time.sleep(2**trial)


def main():
    Path("clips").mkdir(exist_ok=True)
    f = R / "household.csv"
    if not f.exists():
        meta = requests.get(
            "https://huggingface.co/api/datasets/" + DB + "/revision/" + REV, timeout=40
        ).json()
        assert meta["sha"] == REV
        names = [
            v["rfilename"]
            for v in meta["siblings"]
            if v["rfilename"].startswith(("test/", "validation/"))
            and v["rfilename"].endswith(".wav")
        ]
        assert len(names) == 1035
    else:
        names = [x["source"] for x in csv.DictReader(f.open())]
    with concurrent.futures.ThreadPoolExecutor(9) as pool:
        items = []
        for j, q in enumerate(pool.map(download, names), 1):
            items.append(q)
            if j % 150 == 0:
                print(j, flush=True)
    items.sort(key=lambda q: q["token"])
    if f.exists():
        assert list(csv.DictReader(f.open())) == items
    else:
        with f.open("w") as h:
            w = csv.DictWriter(h, fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
    print(len(items), "held out", flush=True)


if __name__ == "__main__":
    main()
