"""Additional weak supervision, audited negative pool and development labels."""

import csv
import io
import json
import sys
import tarfile
from pathlib import Path

from audio4 import SR, R, sig
from compare_labels import get
from frames import CACHE, acoustic, grid
from prep import anno, home, rows
from resources import FILES, verify
from targets import union, wins
from truth8 import TYPES

ROOT = Path(__file__).resolve().parent
CANINE = (
    "Dog",
    "Bark",
    "Yip",
    "Bow-wow",
    "Growling",
    "Whimper (dog)",
    "Howl",
    "Pant (dog)",
)
CATS = {"Cat", "Meow", "Purr", "Caterwaul", "Hiss"}
DEV = ("room", "strong", "extra", "weak", "cal", "valid")


def aslabels(names):
    for k, (_, h) in FILES.items():
        if k.endswith(".tsv"):
            verify(Path(k), h)
    return get(names)


def weak_labels():
    with tarfile.open("meta.tar.gz") as tar:
        m = next(s for s in tar if s.name.endswith("/metadata/train/weak.tsv"))
        return {
            row["filename"]: row["event_labels"].split(",")
            for row in csv.DictReader(
                io.TextIOWrapper(tar.extractfile(m)), delimiter="\t"
            )
        }


def write_pcm(part, source):
    base = CACHE / part
    base.mkdir(exist_ok=True, parents=True)
    info = []
    chunks = []
    i = 0
    with (
        (base / "pcm.bin").open("wb") as pcm,
        (base / "energy.bin").open("wb") as energy,
    ):
        for name, w in source:
            db = acoustic(w)
            info.append([name, len(w), i, i + len(db)])
            db.tofile(energy)
            for clip, g, k in grid(w):
                chunks.append([i + g.start, i + g.stop, k.start, k.stop])
                clip.tofile(pcm)
            i += len(db)
    (base / "manifest.json").write_text(json.dumps(dict(files=info, chunks=chunks)))
    print(part, len(info), "files", i, "frames", len(chunks), "blocks", flush=True)


def pool(part):
    extra = json.loads((R / "extra_sources.json").read_text())
    keep = {r["path"]: r["sha256"] for r in extra}
    used = rows("partitions.csv")
    hashes = {r["sha256"] for r in used}
    videos = {r["video"] for r in used}
    bark = {
        Path(r["path"]).name.split("+")[1]
        for r in rows("sources.csv")
        if "+" in r["path"]
    }
    videos.update(bark)
    if part == "extra":
        assert not set(keep.values()) & hashes
    elif part == "weak":
        hashes.update(keep.values())
        videos.update(n[1:12] for n in keep)
        keep = weak_labels()
    else:
        raise ValueError(part)
    seen = set()
    for name, w in home("real" if part == "extra" else "weak"):
        if name not in keep:
            continue
        sh = sig(w)
        if part == "extra" and keep[name] != sh:
            raise ValueError(name)
        if name[1:12] in videos or sh in hashes or sh in seen:
            continue
        seen.add(sh)
        yield name, w


def label(part):
    if part not in DEV:
        raise ValueError("evaluation labels forbidden")
    base = CACHE / part
    if not (base / "manifest.json").is_file():
        write_pcm(part, pool(part))
    files = json.loads((base / "manifest.json").read_text())["files"]
    names = [a[0] for a in files]
    assert len(names) == len(set(names))
    bark = part in ("strong", "valid")
    orig = anno("train" if part == "strong" else part) if part != "weak" else {}
    group = {r["path"]: r["group"] for r in rows("sources.csv")}
    add = aslabels(names) if not bark else {}
    weak = weak_labels() if part == "weak" else {}
    result = []
    for name, n, left, right in files:
        original = orig.get(Path(name).name, [])
        limit = n / SR
        tags = add.get(name, [])

        def select(types):
            return [(a, b) for a, b, t in tags if t in types]

        def clean(iv):
            return union([(max(0.0, a), min(limit, b)) for a, b in iv])

        broad = clean(original + select(TYPES))
        result.append(
            dict(
                original=clean(original),
                broad=broad,
                animal=clean(select({"Animal", "Domestic animals, pets"})),
                cat=clean(select(CATS)),
                speech=clean(
                    select(
                        {
                            "Speech",
                            "Male speech, man speaking",
                            "Female speech, woman speaking",
                            "Child speech, kid speaking",
                        }
                    )
                ),
                pant=clean(select({"Pant (dog)", "Pant"})),
                bark=clean(select({"Bark", "Yip", "Bow-wow"})),
                rough=clean(select({"Howl", "Growling", "Whimper (dog)"})),
                weak=weak.get(name, []),
                source=group[name] if bark else name[1:12],
            )
        )
    assert len(files) == len(result)
    stats = dict(
        files=len(files),
        sources=len({r["source"] for r in result}),
        original_files=sum(bool(r["original"]) for r in result),
        broad_files=sum(bool(r["broad"]) for r in result),
        cat_files=sum(bool(r["cat"]) for r in result),
        weak_dog=sum("Dog" in r["weak"] for r in result),
        windows=sum(max(1, 1 + (n - SR) // 8000) for _, n, _, _ in files),
        broad_windows=sum(
            int(wins(z["broad"], f[1]).sum())
            for f, z in zip(files, result, strict=True)
        ),
    )
    (base / "supervision.json").write_text(json.dumps(result))
    (ROOT / "results" / ("training_" + part + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(part, stats, flush=True)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        label(part)
