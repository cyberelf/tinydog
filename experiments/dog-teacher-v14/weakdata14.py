"""Training-only environmental clips selected by two independent annotations.
Download by exact table offsets after matching labels and checking source isolation.
"""

import argparse
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import animaldata as data

DATASET = "agkphysics/AudioSet"
REVISION = "0c609e8302cf139307f639c57652032af0a88041"
OUT = Path("domain14")
BASE = OUT / "offsets"
SOURCE = Path("refs/labels/agk.info")


def setup():
    md = json.loads(SOURCE.read_text())
    assert md["id"] == DATASET and md["sha"] == REVISION
    data.DS, data.REV = DATASET, REVISION
    data.TRAIN = sorted(
        (r["rfilename"], r["size"])
        for r in md["siblings"]
        if r["rfilename"].startswith("data/unbal_train/")
    )
    assert len(data.TRAIN) == 870
    data.LOCAL = OUT
    BASE.mkdir(parents=True, exist_ok=True)


def footer(k):
    p = BASE / ("train%03d.bin" % k)
    size = data.TRAIN[k][1]
    if not p.exists():
        z = data.get(k, size - 81920, size)
        if z[-4:] != b"PAR1":
            raise ValueError("bad metadata")
        p.write_bytes(z)
    else:
        z = p.read_bytes()
    start = size - len(z)
    n = struct.unpack("<I", z[-8:-4])[0]
    if n > len(z) - 8:
        raise ValueError("missing footer")
    return data.parse(z[-8 - n : -8])[0][4], start, z


def range_index(k):
    groups, _, _ = footer(k)
    return [(g[1][0][3][12][6].decode(), g[1][0][3][12][5].decode()) for g in groups]


def batch(keys, fn, n):
    with ThreadPoolExecutor(n) as pool:
        res = []
        for i, x in enumerate(pool.map(fn, keys)):
            res.append(x)
            if i % 50 == 0 or i == len(keys) - 1:
                print(fn.__name__, i + 1, len(keys), time.strftime("%T"), flush=True)
    return res


def lookup(n):
    ranges = batch(range(len(data.TRAIN)), range_index, n)
    (OUT / "ranges.json").write_text(json.dumps(ranges))
    return ranges


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    setup()
    lookup(args.workers)
