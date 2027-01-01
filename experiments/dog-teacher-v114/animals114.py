"""FSD50K eval, clip-level labels only. No inherited V90 training clips."""

import csv
import io
import json
import struct
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from choose90 import AVOID, digest
from fetch90 import verify
from fsd90 import REV, get_meta

BASE = f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/{REV}/clips/eval/"
ROOT = Path("animals114")
SIZE = 3037675767
URL = "https://zenodo.org/api/records/4060432/files/FSD50K.eval_audio.zip/content"


def choose():
    Path("staging90").mkdir(exist_ok=True)
    with get_meta("ground_truth") as z:
        rows = list(
            csv.DictReader(
                io.TextIOWrapper(
                    z.open("FSD50K.ground_truth/eval.csv"), encoding="utf-8-sig"
                )
            )
        )
    with get_meta("metadata") as z:
        meta = json.load(z.open("FSD50K.metadata/eval_clips_info_FSD50K.json"))
        original = {
            q["fname"]: q["labels"]
            for q in csv.DictReader(
                io.TextIOWrapper(
                    z.open("FSD50K.metadata/collection/collection_eval.csv"),
                    encoding="utf-8-sig",
                )
            )
        }
    if len(rows) != 10231 or len(meta) != len(rows):
        raise ValueError("unexpected FSD50K inventory")
    out = []
    for row in rows:
        name = row["fname"]
        if not name.isdigit():
            raise ValueError("file identifier")
        labels = set(row["labels"].split(","))
        x = meta[name]
        if "Animal" not in labels or "Music" in labels or not x["uploader"]:
            continue
        if x["license"].removeprefix("http://creativecommons.org/") not in {
            "publicdomain/zero/1.0/",
            "licenses/by/3.0/",
            "licenses/by-nc/3.0/",
        }:
            continue
        desc = " ".join([str(x["title"]), str(x["description"]), *x["tags"]])
        if AVOID.search(desc) or "Music" in original[name].split(","):
            continue
        out.append(
            (
                name,
                digest(x["uploader"]),
                "Dog" in labels,
                "Bark" in labels,
                x["license"],
            )
        )
    out.sort(key=lambda x: int(x[0]))
    if (
        digest(out)
        != "4e656477a701dbc78bd130ca0fe38a34fb8b56851dfe831f1b9183c94c880a01"
    ):
        raise ValueError("selection changed")
    return out


def animal_tags():
    with get_meta("ground_truth") as z:
        rows = csv.DictReader(
            io.TextIOWrapper(
                z.open("FSD50K.ground_truth/eval.csv"), encoding="utf-8-sig"
            )
        )
        return {q["fname"]: q["labels"].split(",") for q in rows}


def fetch_range(a, b):
    for i in range(6):
        with requests.get(
            URL,
            headers={"Range": f"bytes={a}-{b - 1}", "Accept-Encoding": "identity"},
            timeout=(20, 90),
            stream=True,
        ) as r:
            if r.status_code in (429, 500, 502, 503, 504) and i < 5:
                time.sleep(max(2 ** (i + 1), int(r.headers.get("Retry-After") or 0)))
                continue
            r.raise_for_status()
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {a}-{b - 1}/{SIZE}"
            ):
                raise ValueError("wrong range")
            buf = r.content
            if len(buf) != b - a:
                raise ValueError("truncated")
            return buf


def directory():
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "index.zip"
    if not path.exists():
        sig, disk, first, n, m, length, start, comment = struct.unpack(
            "<4s4H2IH", fetch_range(SIZE - 22, SIZE)
        )
        if (sig, disk, first, n, comment) != (
            b"PK\x05\x06",
            1,
            1,
            m,
            0,
        ) or SIZE - start - length not in (22, 98):
            raise ValueError("bad ZIP directory")
        entries = fetch_range(start, start + length)
        path.write_bytes(
            entries + struct.pack("<4s4H2IH", sig, 0, 0, n, m, length, 0, 0)
        )
    with zipfile.ZipFile(path) as z:
        rows = {
            Path(r.filename).name: [r.file_size, r.CRC]
            for r in z.infolist()
            if r.filename.endswith(".wav")
        }
    if (
        len(rows) != 10231
        or digest(rows)
        != "e01383fb12d876dd2595584b065e0863b640e220b0ca3f64e7e42e4b3e0fe20e"
    ):
        raise ValueError("changed directory")
    return rows


def get_audio(k, expected):
    dest = ROOT / (k + ".wav")
    if dest.exists():
        return verify(dest.read_bytes(), expected)
    for t in range(6):
        try:
            with requests.get(BASE + dest.name, timeout=(15, 90), stream=True) as r:
                if r.status_code == 429:
                    time.sleep(max(30, int(r.headers.get("Retry-After") or 0)))
                    continue
                r.raise_for_status()
                content = r.content
            info = verify(content, expected)
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(content)
            tmp.replace(dest)
            return info
        except requests.RequestException:
            if t == 5:
                raise
            time.sleep(2 ** (t + 1))
    raise ValueError("rate limited")


def download():
    rows = choose()
    archive = directory()
    print("inventory", digest(archive), "selection", digest(rows), flush=True)
    print(
        "rows",
        len(rows),
        "sources",
        len({r[1] for r in rows}),
        "dogs",
        sum(r[2] for r in rows),
        "bark",
        sum(r[3] for r in rows),
        "licenses",
        dict(Counter(r[4] for r in rows)),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(get_audio, k, archive[k + ".wav"]) for k, *_ in rows]
        results = []
        for i, job in enumerate(jobs):
            results.append(job.result())
            if i % 50 == 0:
                print(i + 1, len(jobs), time.strftime("%T"), flush=True)
    if (
        digest(results)
        != "b0cb3cf3fa27f03c49a74862b726b3919de5038cc572d451f8fe9f0f3236d16e"
    ):
        raise ValueError("changed source audio")
    print("raw digest", digest(results), flush=True)


if __name__ == "__main__":
    download()
