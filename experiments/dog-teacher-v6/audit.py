"""Account for known shared sources using only IDs and checksums. Never consult test labels."""

import csv
from collections import defaultdict
from pathlib import Path

from audio4 import R, digest, dump, loadjson
from prep import rows

EXTERNAL = "88b959ab71ac73a5d6cf0e4a99506cacf76ea0ff1221cd2f708abc258fd516e2"


def audit():
    ids = defaultdict(list)
    videos = {}
    hashes = {}
    channels = {}

    def assign(table, key, part):
        if table.setdefault(key, part) != part:
            raise ValueError((key, table[key], part))

    for e in rows("sources.csv"):
        k = e["path"]
        if not k.endswith(".wav"):
            continue
        part = {"5": "train", "6": "valid", "-1": "test"}[e["split"]]
        assign(channels, e["group"], part)
        assign(hashes, e["sha256"], part)
        video = k.split("+")[1]
        assign(videos, video, part)
        ids[part].append((video, None))
    for e in rows("partitions.csv") + [
        dict(e, split="extra", video=e["path"][1:12])
        for e in loadjson(R / "extra_sources.json")
    ]:
        part = e["split"]
        assign(videos, e["video"], part)
        assign(hashes, e["sha256"], part)
        start = round(1000 * float(e["path"][13:].split("_")[0]))
        ids[part].append((e["video"], start))
    if Path("cptrain.tsv").is_file():
        assert digest("cptrain.tsv") == EXTERNAL
        with open("cptrain.tsv") as f:
            names = {a["filename"] for a in csv.DictReader(f, delimiter="\t")}
        ext = {(n[:11], int(n[12:-4])) for n in names}
        ext_ids = {v for v, s in ext}
        shared = {
            p: sorted({v for v, s in pairs if v in ext_ids}) for p, pairs in ids.items()
        }
        times = {
            p: len({v for v, s in pairs if (v, s) in ext}) for p, pairs in ids.items()
        }
        dump(
            R / "known_overlap.json",
            {
                "url": "https://github.com/CPJKU/cpjku_dcase24/releases/download/files/external_audioset_strong_train.tsv",
                "sha256": EXTERNAL,
                "external_train_files": len(ext),
                "shared_video_ids": shared,
                "same_start_time": times,
            },
        )
    overlap = loadjson(R / "known_overlap.json")
    assert len(overlap["shared_video_ids"]["fresh"]) == 57
    stats = {
        "local_video_groups_disjoint": True,
        "local_channel_groups_disjoint": True,
        "local_manifest_hashes_disjoint": True,
        "files": {k: len(z) for k, z in ids.items()},
        "external_id_intersections": {
            p: len(x) for p, x in overlap["shared_video_ids"].items()
        },
        "external_same_start": overlap["same_start_time"],
    }
    print(stats)
    dump(R / "audit.json", stats)


if __name__ == "__main__":
    audit()
