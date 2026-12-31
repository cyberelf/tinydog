"""Additional source-disjoint non-dog classes used for development only."""

import concurrent.futures
import csv
import hashlib
import random
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from data import R

URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/"
CATEGORIES = [
    "cat",
    "clapping",
    "coughing",
    "crying_baby",
    "door_wood_creaks",
    "door_wood_knock",
    "breathing",
    "sneezing",
    "laughing",
    "vacuum_cleaner",
    "washing_machine",
    "footsteps",
    "rooster",
    "crow",
    "pig",
    "hen",
    "sheep",
    "glass_breaking",
    "snoring",
    "car_horn",
    "clock_alarm",
    "toilet_flush",
]
local = threading.local()


def plan():
    p = Path("esc50.csv")
    if not p.exists():
        r = requests.get(URL + "meta/esc50.csv", timeout=30)
        r.raise_for_status()
        p.write_bytes(r.content)
    rng = random.Random(3120)
    options = defaultdict(list)
    for r in csv.DictReader(p.open()):
        if r["category"] in CATEGORIES:
            options[r["category"]].append(r)
    items = []
    for key in CATEGORIES:
        items.extend(rng.sample(options[key], 16))
    return items


def one(r):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    p = Path("esc") / r["filename"]
    for attempt in range(6):
        try:
            if not p.exists():
                rep = local.s.get(URL + "audio/" + p.name, timeout=(12, 40))
                rep.raise_for_status()
                assert rep.content[:4] == b"RIFF"
                p.write_bytes(rep.content)
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if "sha256" in r:
                assert sha == r["sha256"]
            return dict(r, sha256=sha)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(1 + attempt)


def fetch():
    Path("esc").mkdir(exist_ok=True)
    manifest = R / "background.csv"
    records = list(csv.DictReader(manifest.open())) if manifest.exists() else plan()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(one, r) for r in records]
        out = []
        for i, job in enumerate(jobs):
            try:
                out.append(job.result())
            except Exception:
                if manifest.exists():
                    raise
                print("unavailable", records[i]["filename"], flush=True)
            if i % 50 == 0:
                print(i, time.strftime("%T"), flush=True)
    assert len(out) >= 300
    if not manifest.exists():
        with manifest.open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    print(len(out), "records")


def make():
    import mlx.core as mx

    from beats import Encoder
    from fbank import batch

    wav = []
    for r in csv.DictReader((R / "background.csv").open()):
        x, sr = sf.read(Path("esc") / r["filename"], dtype="float32")
        assert x.ndim == 1
        w = resample_poly(x, 16000, sr)[:80000]
        wav.extend(w[j : j + 16000] for j in range(0, 64001, 8000))
    encoder = Encoder()
    x = np.stack(wav)
    np.save("bg_pcm.npy", x)
    fields = []
    for j in range(0, len(x), 64):
        f = batch(x[j : j + 64])[:, :96].numpy()
        fields.append(np.array(encoder(mx.array(f))).astype("float16"))
    np.save("bg_beats.npy", np.concatenate(fields))
    print("background embeddings", len(x))


if __name__ == "__main__":
    fetch()
    make()
