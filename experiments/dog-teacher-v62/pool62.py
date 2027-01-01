"""Create a file-level dog-vs-cat training pool from BarkMeowDB, with signal screening."""

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import requests
import shared14
import soundfile as sf
import support14
from cache11 import CACHE
from learning import save
from marks14 import STORE, make
from prepare11 import write_pcm

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
PART = "species62"
DIR = Path("training62")
FILE = "barkmeow_v0.2.tar.gz"
URL = "https://zenodo.org/records/3563990/files/" + FILE + "?download=1"
DIGEST = "d47826703a65cb5a2e11f55f1097202641e0d00bd337003168f3e2ce433b8ee4"
COMPARE = [
    "fresh",
    "test",
    "valid",
    "cal",
    "weak",
    "public",
    "external",
    "animaldev",
    "play",
    "strong",
    "room",
    "extra",
    "animal",
    "supplement",
    "background",
    "domestic",
    "synthetic",
]


def archive():
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / FILE
    if not path.is_file():
        r = requests.get(URL, timeout=(15, 180))
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != DIGEST:
            raise ValueError("download")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("source")
    return path


def recordings():
    with tarfile.open(archive()) as src:
        for item in sorted(src.getmembers(), key=lambda x: x.name):
            if not item.isfile():
                continue
            q = re.fullmatch(r"barkmeow/(cat|dog)/\1_[^/]+\.wav", item.name)
            if q is None:
                continue
            x, s = sf.read(
                io.BytesIO(src.extractfile(item).read()),
                always_2d=True,
                dtype="float32",
            )
            assert s == 16000 and np.isfinite(x).all()
            yield q[1], x.mean(1)


def prepare():
    clips = list(recordings())
    y = np.array([k == "dog" for k, _ in clips])
    if len(clips) != 96 or y.sum() != 46:
        raise ValueError("counts")
    write_pcm(PART, ((str(i), x) for i, (_, x) in enumerate(clips)))
    np.save(CACHE / PART / "y62.npy", y)
    make(PART)


def audit():
    y = np.load(CACHE / PART / "y62.npy")
    keep = np.ones(len(y), bool)
    # Drop potential evaluation matches, also avoid training duplicates and
    # retain only one of any repeated files within this small collection.
    before = shared14.RES, support14.RES
    try:
        shared14.RES = support14.RES = RES
        for key, a in [("external62", COMPARE), ("internal62", [PART])]:
            shared14.scan(a, [PART], key)
            support14.assess(key)
            q = json.loads((STORE / ("support_" + key + ".json")).read_text())
            for row in q:
                assert row["b"][0] == PART
                if not (row["broad"] or abs(row["ncc"]) >= 0.9):
                    continue
                i = row["b"][1]
                if key == "internal62":
                    i = max(i, row["a"][1])
                keep[i] = False
    finally:
        shared14.RES, support14.RES = before
    np.save(CACHE / PART / "ok62.npy", keep)
    summary = {
        "retrieved": len(y),
        "excluded": int((~keep).sum()),
        "compared": COMPARE,
        "dog": int(y[keep].sum()),
        "cat": int((~y[keep]).sum()),
    }
    print(summary, flush=True)
    save(summary, RES / "pool62.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["prepare", "audit"])
    for step in ap.parse_args().steps:
        (prepare if step == "prepare" else audit)()
