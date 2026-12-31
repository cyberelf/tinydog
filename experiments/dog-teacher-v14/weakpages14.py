"""Clip-ID alignment and selective I/O for the unbalanced training release.
Only select single-recording pages. The file labels never supervise frame timing.
"""

import argparse
import hashlib
import json
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from learning import save
from weakdata14 import BASE, OUT, data, footer, setup

from domain14 import RES, sha


def match_from_manifest():
    path = OUT / "training_weak.json"
    spec = json.loads((RES / "weak14.json").read_text())
    if sha(path) != spec["local_digest"]:
        raise ValueError("changed pool")
    rows = json.loads(path.read_text())
    return {r["video"]: dict(r, filename=k) for k, r in rows.items()}


def groups(wanted):
    idx = json.loads((OUT / "ranges.json").read_text())
    ids = sorted(wanted)
    work = []
    for k, shard in enumerate(idx):
        for no, (low, high) in enumerate(shard):
            a, b = bisect_left(ids, low), bisect_right(ids, high)
            if b > a:
                work.append((k, no, set(ids[a:b])))
    return work


def position(k, no, group, footer_start, buf):
    path = BASE / ("%03d-%02d.json" % (k, no))
    if path.exists():
        return json.loads(path.read_text())
    col = group[1][0][3]
    assert col[3] == [b"video_id"] and col[12][3] == 0
    a = col.get(11, col[9])
    b = a + col[7]
    raw = data.get(k, a, b)
    f = data.IndexFile(data.TRAIN[k][1], [(footer_start, buf), (a, raw)])
    pa = pq.ParquetFile(f, pre_buffer=False)
    ids = (
        pa.read_row_group(no, columns=["video_id"], use_threads=False)
        .column("video_id")
        .to_pylist()
    )
    if (
        len(ids) != group[3]
        or len(set(ids)) != len(ids)
        or min(ids).encode() != col[12][6]
        or max(ids).encode() != col[12][5]
    ):
        raise ValueError("id order")
    path.write_text(json.dumps(ids))
    return ids


def locate(job):
    k, no, keys = job
    groups, start, z = footer(k)
    g = groups[no]
    rows = position(k, no, g, start, z)
    entry = g[1][1]
    col = entry[3]
    assert col[3] == [b"audio", b"bytes"] and col[4] == 1 and col[12][3] == 0
    a = entry[4] - start
    if a < 0:
        raise ValueError("audio page offsets not cached")
    ix = data.parse(z[a : a + entry[5]])[0][1]
    left = [x[3] for x in ix] + [g[3]]
    output = {}
    for j, m in enumerate(ix):
        v = rows[left[j]]
        if v not in keys or left[j + 1] != left[j] + 1 or m[2] < 100:
            continue
        output[v] = dict(
            shard=k, page=dict(left=m[1], right=m[1] + m[2], typ="plain", id=0)
        )
    return output


def pick(src, seed="ambient14", limit=2600):
    dogs = {v for v, r in src.items() if r["dog"]}
    cats = {v for v, r in src.items() if r["cat"]}
    key = lambda x: hashlib.sha256((seed + x).encode()).digest()
    rest = sorted(src.keys() - (dogs | cats), key=key)[:limit]
    return {k: src[k] for k in sorted(dogs | cats | set(rest))}


def build(src, path, workers):
    jobs = groups(src)
    result = {}
    print("groups", len(jobs), len(src), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for n, d in enumerate(pool.map(locate, jobs)):
            if d.keys() & result.keys():
                raise ValueError("repeated training clip")
            result.update(d)
            if not n % 150 or n == len(jobs) - 1:
                print(
                    "located",
                    n + 1,
                    len(jobs),
                    len(result),
                    time.strftime("%T"),
                    flush=True,
                )
    selected = {k: dict(src[k], **result[k]) for k in sorted(result)}
    print(
        "selected",
        len(selected),
        Counter(
            "dog" if r["dog"] else "cat" if r["cat"] else "ambient"
            for r in selected.values()
        ),
        flush=True,
    )
    save(selected, path)
    return selected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--dry", type=int)
    a = ap.parse_args()
    setup()
    pool = pick(match_from_manifest())
    if a.dry:
        pool = dict(list(pool.items())[: a.dry])
    path = OUT / ("pilot.json" if a.dry else "pool.json")
    selected = build(pool, path, a.workers)
    if a.audio:
        data.download(selected, a.workers)
