"""Prepare untouched public evaluation waveforms and flag known prior exposure.

This module never reads the event TSV. Keep all originals and define source
exclusions before any benchmark labels can be processed.
"""

import csv
import io
import json
import re
import tarfile
from pathlib import Path

from animalprep import previous
from audio4 import digest, sig, signal
from cache11 import CACHE, index
from prepare11 import ROOT, write_pcm
from publicdata import PATH

SHA = "915e36102c1836e7e8be35bb4884dd6cb525cfbd29479ebf107c084625b9765c"


def video(path):
    m = re.fullmatch(r"Y?(.{11})_[0-9.]+_[0-9.]+\.wav", Path(path).name)
    if not m:
        raise ValueError("unrecognized video key", path)
    return m[1]


def reserve():
    if digest(PATH) != SHA:
        raise ValueError("archive SHA")
    used = set()
    for p in ("room", "weak", "extra", "cal", "fresh", "strong", "valid", "test"):
        for k, *_ in index(p)["files"]:
            used.add(k[1:12] if "/" not in k else k.split("+")[1])
    upstream = set()
    with open("audioset_train_strong.tsv") as f:
        for k, a, b, t in csv.reader(f, delimiter="\t"):
            upstream.add(k[:11])
    hashes = previous()
    records = []
    media = set()

    def source():
        with tarfile.open(PATH, "r|gz") as f:
            for z in f:
                if not z.isfile() or not z.name.endswith(".wav") or "/._" in z.name:
                    continue
                path = Path(z.name).name
                key = video(path)
                w = signal(io.BytesIO(f.extractfile(z).read()))
                h = sig(w)
                records.append(
                    dict(
                        video=key,
                        digest=h,
                        seen_local=key in used or h in hashes,
                        known_pretrain=key in upstream,
                        duplicate=h in media,
                    )
                )
                media.add(h)
                yield path, w

    write_pcm("public", source())
    dest = CACHE / "public"
    (dest / "sources.json").write_text(json.dumps(records))
    known = {v["video"] for v in records}
    possible = json.loads(Path("animal_data/eligible.json").read_text())
    stats = dict(
        archive=SHA,
        files=len(records),
        sources=len(known),
        local=sum(v["seen_local"] for v in records),
        known_pretrain=sum(v["known_pretrain"] for v in records),
        duplicates=sum(v["duplicate"] for v in records),
        animal_candidates_to_remove=len(set(possible) & known),
    )
    print(stats, flush=True)
    (ROOT / "results" / "reservation.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )


if __name__ == "__main__":
    reserve()
