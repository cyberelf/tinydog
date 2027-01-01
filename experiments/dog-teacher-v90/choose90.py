"""Select only relevant non-music training examples, with limits per uploader."""

import csv
import hashlib
import io
import json
import re
from collections import Counter

from fsd90 import LOCAL, RES, REV, get_meta, load

META = LOCAL / "selection.json"
CATEGORIES = [
    ("dog", 800, 32, ["Dog"]),
    ("cat", 300, 18, ["Cat"]),
    ("growl", 48, 8, ["Growling"]),
    ("livestock", 105, 6, ["Livestock_and_farm_animals_and_working_animals"]),
    ("wild", 65, 5, ["Wild_animals"]),
    ("breath", 155, 9, ["Breathing", "Sigh"]),
    ("mouth", 92, 6, ["Chewing_and_mastication", "Sneeze", "Cough"]),
    ("cry", 60, 6, ["Crying_and_sobbing"]),
    ("child", 70, 5, ["Child_speech_and_kid_speaking"]),
    ("shout", 100, 5, ["Shout", "Screaming"]),
    ("laugh", 75, 6, ["Laughter"]),
    (
        "impact",
        75,
        6,
        ["Door", "Knock", "Dishes_and_pots_and_pans", "Rattle", "Squeak"],
    ),
    (
        "water",
        70,
        6,
        ["Splash_and_splatter", "Sink_(filling_or_washing)", "Water_tap_and_faucet"],
    ),
    ("steps", 46, 6, ["Walk_and_footsteps", "Run"]),
]
AVOID = re.compile(
    r"music|instrument|singing|karaoke|song|guitar|piano|violin|beatbox|rhythm|drum|orchestra|vocalist|singer|soundtrack|trombone|saxophone|melody|remix|concert|phonograph|radio|backing track|synthesizer|musica|ukulele|harmonica|rock.band|television|\btv\b",
    re.I,
)
DOG = re.compile(
    r"\bdogs?\b|doggy|doggie|pupp|canine|bark|woof|chien|hund|perro|bow.?wow|hound|k9|howl",
    re.I,
)


def digest(s):
    return hashlib.sha256(
        json.dumps(s, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def choose():
    rows, tags = load()
    with get_meta("metadata") as f:
        data = csv.DictReader(
            io.TextIOWrapper(
                f.open("FSD50K.metadata/collection/collection_dev.csv"),
                encoding="utf-8-sig",
            )
        )
        original = {r["fname"]: r["labels"] for r in data}
    records = []
    counts = Counter()
    users = Counter()
    for r in sorted(rows, key=lambda q: digest([9001, q["fname"]])):
        if r["split"] != "train":
            continue
        name = r["fname"]
        if not name.isdigit():
            raise ValueError("file")
        lab = set(r["labels"].split(","))
        meta = tags[name]
        if "sampling+" in meta["license"]:
            continue
        if not meta.get("uploader"):
            continue
        text = " ".join(
            [
                str(meta["title"]),
                str(meta["description"]),
                " ".join(meta["tags"]),
                original[name],
                r["labels"],
            ]
        )
        if AVOID.search(text) or ("Dog" not in lab and DOG.search(text)):
            continue
        if "Dog" in lab and "Cat" in lab:
            continue
        for key, maximum, per, members in CATEGORIES:
            if not lab.intersection(members):
                continue
            uid = digest(meta["uploader"])
            if users[key, uid] < per and counts[key] < maximum:
                users[key, uid] += 1
                counts[key] += 1
                records.append(
                    dict(
                        name=name,
                        label=key,
                        source=uid,
                        subtypes=original[name].split(","),
                        lic=meta["license"],
                    )
                )
            break
    records.sort(key=lambda q: int(q["name"]))
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("duplicate id")
    return records


def save(path, d):
    if path.exists():
        if json.loads(path.read_text()) != d:
            raise ValueError("different " + path.name)
    else:
        path.write_text(
            json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    records = choose()
    save(META, records)
    info = dict(
        revision=REV,
        digest=digest(records),
        total=len(records),
        dog_uploaders=len({r["source"] for r in records if r["label"] == "dog"}),
        all_uploaders=len({r["source"] for r in records}),
        licenses=dict(Counter(r["lic"] for r in records)),
        classes=dict(Counter(r["label"] for r in records)),
    )
    save(RES / "selection90.json", info)
    print(info, flush=True)
