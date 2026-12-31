"""Fetch pinned, sampled Hugging Face sources into the current scratch directory."""

import csv
import hashlib
import json
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

DS = "DogSpeak_Dataset"
BD = "Barkopedia-Dog-Vocal-Detection"
REVS = {
    DS: "34c9047dcff6744700ce772d6acb313884ba8b14",
    BD: "23c53b3256a08933cb8a4f82a045d7dd19f83ccb",
}
local = threading.local()


def get(u, wav=False):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    for i in range(5):
        try:
            r = local.s.get(u, timeout=(10, 45))
            if r.status_code == 429:
                time.sleep(int(r.headers.get("retry-after", "60")) + 5)
                continue
            r.raise_for_status()
            if wav and (r.content[:4] != b"RIFF" or len(r.content) < 45):
                raise ValueError("bad WAV")
            return r.content
        except (requests.RequestException, ValueError) as e:
            if i == 4:
                raise RuntimeError(str(e)[:100]) from e
            time.sleep(i + 1)
    raise RuntimeError("rate limit")


def fetch(item):
    db, name = item
    dest = Path(name)
    if not dest.exists():
        data = get(
            f"https://huggingface.co/datasets/ArlingtonCL2/{db}/resolve/{REVS[db]}/"
            + quote(name),
            name.endswith(".wav"),
        )
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
    return dest


def listing(db, path):
    p = Path(path)
    if not p.exists():
        p.write_bytes(
            get(
                f"https://huggingface.co/api/datasets/ArlingtonCL2/{db}/revision/{REVS[db]}"
            )
        )
    d = json.loads(p.read_bytes())
    assert d["sha"] == REVS[db]
    return [s["rfilename"] for s in d["siblings"]]


def plan():
    rng = random.Random(804)
    groups = defaultdict(list)
    for name in sorted(listing(DS, "all.json")):
        if name.endswith(".wav"):
            groups[int(re.search(r"_dog_(\d+)", name).group(1))].append(name)
    for names in groups.values():
        rng.shuffle(names)
    ds = [
        (DS, names[j]) for j in range(20) for names in groups.values() if j < len(names)
    ]
    bd = [
        (BD, n)
        for n in listing(BD, "bd.json")
        if n.split("/")[0] in ("strong_audios", "valid_audios", "test_audios")
        and n.endswith(".wav")
    ]
    rng.shuffle(bd)
    work = [
        (BD, f"{a}_audios_tsv/{b}.tsv")
        for a, b in [("strong", "train"), ("valid", "valid"), ("test", "test")]
    ]
    for j in range(max(len(ds), len(bd))):
        if j < len(ds):
            work.append(ds[j])
        if j < len(bd):
            work.append(bd[j])
    return work


if __name__ == "__main__":
    import sys

    manifest = Path(__file__).parent / "results" / "sources.csv"
    if manifest.exists():
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        work = [(r["db"], r["path"]) for r in rows]
    else:
        work = plan()
    if len(sys.argv) > 1:
        # Reuse verified copies from the preceding listening experiment.
        base = Path(sys.argv[1])
        with (base / "results.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                p = Path(r["原始路径"])
                raw = (base / "audio" / (r["盲号"] + ".wav")).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == r["匿名音频SHA256"]
                if (DS, str(p)) not in work:
                    work.append((DS, str(p)))
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(raw)
    print(len(work), "files", flush=True)
    with ThreadPoolExecutor(14) as pool:
        jobs = {pool.submit(fetch, it): it for it in work}
        for i, j in enumerate(as_completed(jobs)):
            try:
                j.result()
            except (OSError, RuntimeError, ValueError) as e:
                print("failed", jobs[j], str(e)[:100], flush=True)
            if i % 100 == 0:
                print(i, time.strftime("%T"), flush=True)
    if manifest.exists():
        for r in rows:
            assert (
                hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"]
            ), r["path"]
