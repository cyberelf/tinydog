"""Join weak annotations *only* to the in-domain training pool.
Do not import AudioSet clip labels for any held-out recording.
"""

import csv
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

from distractors12 import blocked
from learning import save

from domain14 import RES, sha

LABELS = Path("refs/labels")
DOG = set(range(74, 81))
CAT = set(range(81, 86))
EXCLUDE = set(range(137, 283)) | set(range(27, 34))


def listing(part):
    with tarfile.open("meta.tar.gz") as f:
        m = next(e for e in f if e.name.endswith("/metadata/train/" + part))
        text = f.extractfile(m).read().decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def parse(n):
    m = re.fullmatch(r"Y(.{11})_(\d+\.\d+)_(\d+\.\d+)\.wav", n)
    if m is None:
        raise ValueError("unrecognized training filename")
    return m[1], round(float(m[2]) * 1000), round(float(m[3]) * 1000)


def match():
    rows = listing("ture_unlabel_in_domain.tsv")
    original = {e["filename"] for e in listing("unlabel_in_domain.tsv")}
    avoid = blocked()
    avoid.update(json.loads(Path("background12/pool.json").read_text()))
    candidates = {}
    rejected = Counter()
    for r in rows:
        n = r["filename"]
        if n not in original:
            raise ValueError("unmatched archive filename")
        v, a, b = parse(n)
        if v in avoid:
            rejected["other_set"] += 1
            continue
        candidates[v, a, b] = n
    ix = {
        r["mid"]: int(r["index"])
        for r in csv.DictReader((LABELS / "class_labels_indices.csv").open())
    }
    ids = {k[0] for k in candidates}
    names = {}
    nrows = {}
    digest = {}
    for split, expected in [("balanced", 22160), ("unbalanced", 2041789)]:
        p = LABELS / (split + "_train_segments.csv")
        number = 0
        with p.open() as f:
            for row in f:
                if row.startswith("#"):
                    continue
                number += 1
                if row[:11] not in ids:
                    continue
                v, i, j, encoded = next(csv.reader([row], skipinitialspace=True))
                k = (v, round(float(i) * 1000), round(float(j) * 1000))
                if k not in candidates:
                    continue
                tags = {ix[t] for t in encoded.split(",")}
                if tags & EXCLUDE:
                    rejected["excluded_tags"] += 1
                    continue
                name = candidates[k]
                if name in names:
                    raise ValueError("duplicate training label")
                names[name] = dict(
                    video=v,
                    tags=sorted(tags),
                    dog=bool(tags & DOG),
                    cat=bool(tags & CAT),
                    partition=split,
                )
        nrows[split] = number
        if number != expected:
            raise ValueError((split, number, expected))
        digest[p.name] = sha(p)
    return rows, candidates, names, rejected, nrows, digest


def main():
    rows, candidates, names, rejected, nrows, digest = match()
    summary = dict(
        manifest=len(rows),
        eligible=len(candidates),
        matches=len(names),
        rejections=dict(rejected),
        counts={k: sum(r[k] for r in names.values()) for k in ("dog", "cat")},
        source_counts=nrows,
        hashes=digest,
    )
    print(summary, flush=True)
    data = Path("domain14")
    data.mkdir(exist_ok=True)
    save(names, data / "training_weak.json")
    summary["local_digest"] = sha(data / "training_weak.json")
    save(summary, RES / "weak14.json")


if __name__ == "__main__":
    main()
