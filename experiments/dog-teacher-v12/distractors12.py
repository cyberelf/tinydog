"""Acquire difficult *training* sounds by category, never by benchmark error or test score."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import animaldata as data
from independent12 import DATASET, REVISION, ROOT
from independent12 import configure as setup

DIR = Path("background12")
FAMILIES = {
    "canine": (data.DOG, 1200),
    "feline": (data.CAT - {"Hiss"}, 500),
    "animal": (
        {
            "Bleat",
            "Pig",
            "Oink",
            "Roar",
            "Goat",
            "Cluck",
            "Croak",
            "Squeal",
            "Moo",
            "Chicken, rooster",
            "Neigh, whinny",
            "Snort (horse)",
            "Wild animals",
            "Livestock, farm animals, working animals",
            "Roaring cats (lions, tigers)",
        },
        520,
    ),
    "breath": (
        {
            "Snoring",
            "Snort",
            "Yawning",
            "Yawn",
            "Sigh",
            "Sniff",
            "Pant",
            "Grunt",
            "Chewing, mastication",
            "Throat clearing",
            "Breathing",
            "Gasp",
            "Cough",
            "Sneeze",
            "Whimper",
        },
        550,
    ),
    "child": (
        {
            "Babbling",
            "Baby laughter",
            "Baby cry, infant cry",
            "Child speech, kid speaking",
            "Children shouting",
            "Children playing",
            "Crying, sobbing",
            "Wail, moan",
        },
        480,
    ),
    "call": (
        {"Yell", "Shout", "Screaming", "Laughter", "Chuckle, chortle", "Whoop"},
        420,
    ),
    "room": (
        {
            "Water tap, faucet",
            "Frying (food)",
            "Splash, splatter",
            "Dishes, pots, and pans",
            "Slap, smack",
            "Rustle",
            "Squeak",
            "Clicking",
            "Rattle",
            "Hiss",
        },
        470,
    ),
}


def configure():
    setup()
    md = json.loads(Path("allstrong12.json").read_text())
    assert data.DS == DATASET and md["sha"] == REVISION
    data.TRAIN = [
        (a["rfilename"], a["size"])
        for a in md["siblings"]
        if a["rfilename"].startswith("data/train-")
    ]
    assert len(data.TRAIN) == 216
    data.LOCAL = DIR
    DIR.mkdir(exist_ok=True)


def blocked():
    used = set()
    for p in (
        "room",
        "extra",
        "cal",
        "weak",
        "fresh",
        "valid",
        "strong",
        "test",
        "supplement",
    ):
        rows = json.loads(Path("cache10", p, "manifest.json").read_text())["files"]
        used.update(n.split("+")[1] if "/" in n else n[1:12] for n, *_ in rows)
    used.update(
        e["video"] for e in json.loads(Path("cache10/public/sources.json").read_text())
    )
    used.update(json.loads(Path("animal_data/eligible.json").read_text()))
    with open("audioset_eval_strong.tsv") as f:
        used.update(line[:11] for line in f)
    return used


def sources():
    with open("mid_to_display_name.tsv") as f:
        idx = dict(csv.reader(f, delimiter="\t"))
    labels = defaultdict(list)
    with open("audioset_train_strong.tsv") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for clip, a, b, t in r:
            labels[clip].append((float(a), float(b), idx[t]))
    count = Counter(c[:11] for c in labels)
    reserved = blocked()
    possible = {}
    for c, events in labels.items():
        v = c[:11]
        if v in reserved or count[v] != 1:
            continue
        cls = {t for a, b, t in events}
        if any(data.tune(t) for t in cls):
            continue
        for family, (want, limit) in FAMILIES.items():
            if want & cls:
                possible[v] = dict(clip=c, events=events, family=family)
                break
    return possible


def select():
    possible = sources()
    found = defaultdict(dict)
    print(len(possible), Counter(a["family"] for a in possible.values()), flush=True)
    for k in range(len(data.TRAIN)):
        for v, r in data.subset(k).items():
            if v not in possible or any(data.tune(t) for t in r["human"]):
                continue
            src = possible[v]
            family = src["family"]
            label = FAMILIES[family][0]
            a = {(l, u, t) for l, u, t in src["events"] if t in label}
            b = {
                (round(e["start"], 3), round(e["end"], 3), e["event_name"])
                for e in r["events"]
            }
            if not a & b:
                continue
            if family != "canine" and (
                data.DOG & set(r["human"]) or any(t in data.DOG for _, _, t in b)
            ):
                continue
            if v in found[family]:
                raise ValueError("duplicate input")
            found[family][v] = dict(src, page=r["page"], shard=k)
        if not k % 5:
            print(
                k, sum(len(s) for s in found.values()), time.strftime("%T"), flush=True
            )
    keep = {}
    for family, byid in found.items():
        n = FAMILIES[family][1]
        for v in sorted(
            byid, key=lambda t: hashlib.sha256(("tinydog-more-" + t).encode()).digest()
        )[:n]:
            if v in keep:
                raise ValueError("overlap")
            keep[v] = byid[v]
    path = DIR / "pool.json"
    path.write_text(json.dumps(keep, sort_keys=True))
    stats = dict(
        eligible={k: len(m) for k, m in found.items()},
        retained=Counter(v["family"] for v in keep.values()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    print(stats, flush=True)
    (ROOT / "results" / "background_selection.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    return keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    configure()
    pool = select()
    if a.audio:
        data.download(pool, a.workers)
