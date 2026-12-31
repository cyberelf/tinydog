"""Audit ontology mapping on room/cal. Never replace the benchmark truth."""

import csv
from collections import defaultdict
from pathlib import Path
from prep import anno, rows


def key(name):
    return name[1:12] + "_" + str(round(1000 * float(name[13:].split("_")[0])))


def get(names):
    wanted = {key(n): n for n in names}
    assert len(wanted) == len(names)
    with open("mid_to_display_name.tsv") as f:
        index = dict(csv.reader(f, delimiter="\t"))
    labels = defaultdict(list)
    for split in ("train", "eval"):
        with open("audioset_" + split + "_strong.tsv") as f:
            for k, a, b, tag in csv.reader(f, delimiter="\t"):
                if k in wanted:
                    labels[wanted[k]].append((float(a), float(b), index[tag]))
    return labels


TAGS = [
    "Dog",
    "Bark",
    "Yip",
    "Bow-wow",
    "Growling",
    "Whimper (dog)",
    "Howl",
    "Pant (dog)",
    "Cat",
    "Meow",
    "Pant",
    "Snoring",
]
if __name__ == "__main__":
    dev = anno("cal")
    stats = {}
    for part in ["room", "cal"]:
        names = [r["path"] for r in rows("partitions.csv") if r["split"] == part]
        labels = get(names)
        print(part, len(names), len(labels))
        summary = {}
        for target in TAGS:
            clips = {
                k for k, ev in labels.items() if any(t == target for a, b, t in ev)
            }
            matches = [
                any(min(b, y) > max(a, x) for x, y in dev[k])
                for k in clips
                for a, b, t in labels[k]
                if t == target
            ]
            summary[target] = dict(
                files=len(clips), events=len(matches), overlap=sum(matches)
            )
            print(target, len(clips), len(matches), sum(matches))
        stats[part] = dict(files=len(names), matched=len(labels), events=summary)
    import json

    (Path(__file__).parent / "results" / "mapping.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
