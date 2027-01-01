"""Obtain the official FSD50K development inventory before selecting any clips."""

import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import requests

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOCAL = Path("staging90")
CLIPS = LOCAL / "audio"
REV = "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b"
BASE = f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/{REV}/clips/dev/"
META = {
    "ground_truth": (334701, "ca27382c195e37d2269c4c866dd73485"),
    "metadata": (6700838, "b9ea0c829a411c1d42adb9da539ed237"),
}


def get_meta(k):
    n, h = META[k]
    filename = f"FSD50K.{k}.zip"
    dest = LOCAL / filename
    if dest.exists():
        b = dest.read_bytes()
    else:
        for i in range(5):
            try:
                url = (
                    f"https://zenodo.org/api/records/4060432/files/{filename}/content"
                    if i % 2 == 0
                    else f"https://zenodo.org/records/4060432/files/{filename}?download=1"
                )
                r = requests.get(url, timeout=45)
                r.raise_for_status()
                b = r.content
                if len(b) != n or hashlib.md5(b).hexdigest() != h:
                    raise ValueError("archive mismatch")
                dest.write_bytes(b)
                break
            except (requests.RequestException, ValueError):
                if i == 4:
                    raise
                time.sleep(2**i)
    if len(b) != n or hashlib.md5(b).hexdigest() != h:
        raise ValueError("metadata changed")
    return ZipFile(io.BytesIO(b))


def load():
    with get_meta("ground_truth") as z:
        ann = list(
            csv.DictReader(
                io.TextIOWrapper(
                    z.open("FSD50K.ground_truth/dev.csv"), encoding="utf-8-sig"
                )
            )
        )
    with get_meta("metadata") as z:
        desc = json.load(z.open("FSD50K.metadata/dev_clips_info_FSD50K.json"))
    if len(ann) != 40966 or len(desc) != 40966:
        raise ValueError("inventory")
    return ann, desc


if __name__ == "__main__":
    LOCAL.mkdir(exist_ok=True)
    for k in META:
        with get_meta(k) as f:
            print(k, len(f.namelist()), flush=True)
    a, b = load()
    print(len(a), len(b), list(a[0]), list(b[a[0]["fname"]]))
