"""Predeclare a new, related-task stress test from the official AudioSet Strong evaluation split.

Select by domestic sound families, exclude all known videos and upstream strong training.
No selection by model score, difficulty or duration of a dog sound. Never train or tune
on this split. This subset is not representative of continuous residential audio.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import animaldata as data
import requests

DATASET = "enyoukai/AudioSet-Strong"
REVISION = "e73e1318430f2ce3fce12cfd26229b0be203642e"
DIRECTORY = Path("fullprobe")
RULES = (
    data.DOG
    | data.CAT
    | {
        "Domestic animals, pets",
        "Kitchen and dining room sounds",
        "Dishes, pots, and pans",
        "Bathroom sounds",
        "Inside, small room",
        "Blender, food processor",
        "Frying (food)",
        "Electric shaver, electric razor",
        "Electric toothbrush",
        "Vacuum cleaner",
        "Water tap, faucet",
        "Alarm clock",
        "Baby cry, infant cry",
    }
)
ROOT = Path(__file__).resolve().parent


def configure():
    p = Path("allstrong12.json")
    if not p.exists():
        r = requests.get(
            f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}?blobs=true",
            timeout=(10, 75),
        )
        r.raise_for_status()
        p.write_bytes(r.content)
    db = json.loads(p.read_text())
    assert db["sha"] == REVISION
    data.DS = DATASET
    data.REV = REVISION
    data.TRAIN = [
        (k["rfilename"], k["size"])
        for k in db["siblings"]
        if k["rfilename"].startswith("data/test-")
    ]
    assert len(data.TRAIN) == 39
    data.LOCAL = DIRECTORY
    DIRECTORY.mkdir(exist_ok=True)


def ids():
    seen = set()
    for part in ["room", "extra", "cal", "weak", "fresh", "valid", "strong", "test"]:
        rows = json.loads(Path("cache10", part, "manifest.json").read_text())["files"]
        seen.update(k.split("+")[1] if "/" in k else k[1:12] for k, *_ in rows)
    seen.update(
        e["video"] for e in json.loads(Path("cache10/public/sources.json").read_text())
    )
    seen.update(
        Path(s["rfilename"]).name.split("+")[1]
        for s in json.loads(Path("bark_extra.json").read_text())["siblings"]
        if s["rfilename"].endswith(".wav")
    )
    with open("audioset_train_strong.tsv") as f:
        seen.update(r.split("\t")[0][:11] for r in f)
    cp = Path("external_audioset_strong_train.tsv")
    if not cp.is_file():
        r = requests.get(
            "https://github.com/CPJKU/cpjku_dcase24/releases/download/files/external_audioset_strong_train.tsv",
            timeout=(16, 75),
        )
        r.raise_for_status()
        cp.write_bytes(r.content)
    if (
        hashlib.sha256(cp.read_bytes()).hexdigest()
        != "88b959ab71ac73a5d6cf0e4a99506cacf76ea0ff1221cd2f708abc258fd516e2"
    ):
        raise ValueError("wrong metadata version")
    with cp.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            seen.add(Path(row["filename"]).name[:11])
    return seen


def candidates():
    with open("mid_to_display_name.tsv") as f:
        idx = dict(csv.reader(f, delimiter="\t"))
    source = defaultdict(list)
    with open("audioset_eval_strong.tsv") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        for k, a, b, t in rows:
            source[k].append((float(a), float(b), idx[t]))
    unique = Counter(k[:11] for k in source)
    seen = ids()
    eligible = {}
    for k, ev in source.items():
        v = k[:11]
        if v in seen or unique[v] != 1:
            continue
        tags = {q[2] for q in ev}
        if not (tags & RULES) or any(data.tune(t) for t in tags):
            continue
        eligible[v] = dict(clip=k, events=ev)
    return eligible


def select():
    files = candidates()
    keep = {}
    print("candidates from official evaluation:", len(files), flush=True)
    for k in range(len(data.TRAIN)):
        for v, r in data.subset(k).items():
            if v not in files:
                continue
            if any(data.tune(t) for t in r["human"]):
                continue
            reference = {(a, b, t) for a, b, t in files[v]["events"] if t in RULES}
            listed = {
                (round(e["start"], 3), round(e["end"], 3), e["event_name"])
                for e in r["events"]
            }
            if not reference & listed:
                continue
            if v in keep:
                raise ValueError("duplicate video")
            keep[v] = dict(clip=files[v]["clip"], page=r["page"], shard=k)
        print("index", k, len(keep), flush=True)
    # Only references to waveform pages, no class labels or interval times.
    path = DIRECTORY / "eval_slices.json"
    path.write_text(json.dumps(keep, sort_keys=True))
    report = dict(
        candidates=len(files),
        retained=len(keep),
        archive_revision=REVISION,
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rule=sorted(RULES),
    )
    (ROOT / "results" / "external_selection.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return keep


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["index", "download"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    configure()
    if a.action == "index":
        select()
    else:
        d = json.loads((DIRECTORY / "eval_slices.json").read_text())
        data.download(d, a.workers)
