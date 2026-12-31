"""Fetch supplementary Barkopedia training audio only from unseen channels.

No labels are assigned by filename, by directory or by region selection.
The final collection is training-only, including its weakly labeled clips.
"""

import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from audio4 import digest, sig, signal
from cache11 import CACHE, index
from fetch import BASE, fetch
from fit12 import RES
from learning import save
from prepare11 import write_pcm

REPO = "ArlingtonCL2/Barkopedia-Dog-Vocal-Detection"
REV = "23c53b3256a08933cb8a4f82a045d7dd19f83ccb"


def source():
    file = Path("bark_extra.json")
    if not file.exists():
        resp = requests.get(
            f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true",
            timeout=(15, 100),
        )
        resp.raise_for_status()
        file.write_bytes(resp.content)
    db = json.loads(file.read_text())
    assert db["sha"] == REV and REV in BASE and REPO in BASE
    data = []
    for r in db["siblings"]:
        name = r["rfilename"]
        if not name.endswith(".wav"):
            continue
        if (
            not re.fullmatch("[A-Za-z0-9_+./-]+", name)
            or ".." in name
            or Path(name).is_absolute()
        ):
            raise ValueError("path")
        ch, v, part = Path(name).stem.split("+")
        data.append(
            dict(
                path=name,
                sha256=r["lfs"]["sha256"],
                ch=ch,
                v=v,
                split=name.split("/")[0],
            )
        )
    return data


def select(data):
    bark = {"strong_audios", "valid_audios", "test_audios"}
    labeled = [r for r in data if r["split"] in bark]
    channels = {r["ch"] for r in labeled}
    videos = {r["v"] for r in labeled}
    hashes = {r["sha256"] for r in labeled}
    for p in ["room", "extra", "weak", "cal", "fresh"]:
        videos.update(z[0][1:12] for z in index(p)["files"])
    videos.update(
        r["video"] for r in json.loads((CACHE / "public" / "sources.json").read_text())
    )
    videos.update(json.loads(Path("animal_data/eligible.json").read_text()))
    keep = []
    counts = Counter()
    for r in data:
        if r["split"] not in ("weak_audios", "unlabeled_audios"):
            continue
        if r["ch"] in channels:
            counts["known_channel"] += 1
        elif r["v"] in videos:
            counts["known_video"] += 1
        elif r["sha256"] in hashes:
            counts["known_hash"] += 1
        else:
            keep.append(r)
            hashes.add(r["sha256"])
    return sorted(keep, key=lambda r: r["sha256"]), dict(counts)


def prepare(rows, counts):
    retained = []
    duplicates = set()
    from animalprep import previous

    old = previous()
    old.update(
        r["digest"] for r in json.loads((CACHE / "public" / "sources.json").read_text())
    )
    for part in ["animal", "animaldev"]:
        from cache11 import waves

        for _, x in waves(part):
            old.add(sig(x))
    samples = 0

    def audio():
        nonlocal samples
        for row in rows:
            path = Path(row["path"])
            assert digest(path) == row["sha256"]
            w = signal(path)
            if len(w) < 16000 or len(w) > 16000 * 90 or max(abs(w)) < 1e-4:
                continue
            h = sig(w)
            if h in old or h in duplicates:
                continue
            duplicates.add(h)
            samples += len(w)
            retained.append(row)
            yield row["path"], w

    write_pcm("supplement", audio())
    summary = dict(
        used_for="training only, no inherited weak labels",
        fetched=len(rows),
        excluded=counts,
        retained=len(retained),
        duration_seconds=samples / 16000,
        channels=len({r["ch"] for r in retained}),
        videos=len({r["v"] for r in retained}),
        split=Counter(r["split"] for r in retained),
    )
    save(summary, RES / "supplement.json")
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    rows, counts = select(source())
    print("Eligible clips", len(rows), counts, flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for j, _ in enumerate(pool.map(fetch, rows)):
            if j % 100 == 0:
                print(j, time.strftime("%T"), flush=True)
    if a.prepare:
        prepare(rows, counts)
