"""Retrieve only relevant audio slices from the pinned training set.

Read the official AudioSet training annotations first. Use parquet page indices
and explicit byte ranges so the entire animal corpus is never materialized.
"""

import csv
import hashlib
import io
import json
import struct
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow
import pyarrow.parquet as pq
import requests
from thrift.protocol.TCompactProtocol import TCompactProtocol
from thrift.Thrift import TType as T
from thrift.transport.TTransport import TMemoryBuffer

DS = "enyoukai/AudioSet-Strong-Animals"
REV = "804fa9ccfa8251edb08c5721471bdde9638adc62"
SERVER = "https://datasets-server.huggingface.co"
DOG = {
    "Bark",
    "Bow-wow",
    "Dog",
    "Yip",
    "Growling",
    "Whimper (dog)",
    "Howl",
    "Pant (dog)",
}
CAT = {"Meow", "Cat", "Caterwaul", "Purr", "Hiss"}
LOCAL = Path("animal_data")
worker = threading.local()


def population():
    videos = set()
    for p in ("room", "weak", "extra", "cal", "fresh", "strong", "valid", "test"):
        for name, *_ in json.loads(Path("cache10", p, "manifest.json").read_text())[
            "files"
        ]:
            videos.add(name[1:12] if "/" not in name else name.split("+")[1])
    with open("mid_to_display_name.tsv") as f:
        idx = dict(csv.reader(f, delimiter="\t"))
    raw = defaultdict(list)
    with open("audioset_train_strong.tsv") as f:
        lines = csv.reader(f, delimiter="\t")
        next(lines)
        for k, a, b, t in lines:
            raw[k].append((float(a), float(b), idx[t]))
    c = Counter(k[:11] for k in raw)
    out = {}
    for k, z in raw.items():
        if c[k[:11]] != 1 or k[:11] in videos:
            continue
        labels = {t for a, b, t in z}
        tags = labels & (DOG | CAT)
        if not tags or any(tune(t) for t in labels):
            continue
        out[k[:11]] = dict(clip=k, events=z)
    return out


def tune(t):
    return any(
        s in t.lower()
        for s in ("music", "singing", "song", "rap, hip hop", "guitar", "piano")
    )


def parse(b):
    t = TMemoryBuffer(b)
    p = TCompactProtocol(t)

    def take(ty):
        if ty == T.STRUCT:
            p.readStructBegin()
            x = {}
            while True:
                name, kind, fid = p.readFieldBegin()
                if not kind:
                    break
                x[fid] = take(kind)
                p.readFieldEnd()
            p.readStructEnd()
            return x
        if ty == T.LIST:
            vt, n = p.readListBegin()
            z = [take(vt) for _ in range(n)]
            p.readListEnd()
            return z
        return {
            T.BOOL: p.readBool,
            T.BYTE: p.readByte,
            T.I16: p.readI16,
            T.I32: p.readI32,
            T.I64: p.readI64,
            T.DOUBLE: p.readDouble,
            T.STRING: p.readBinary,
        }[ty]()

    return take(T.STRUCT), t.cstringio_buf.tell()


def sound(v, b):
    from math import gcd
    from re import fullmatch

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if not fullmatch("[A-Za-z0-9_-]{11}", v):
        raise ValueError("id")
    out = LOCAL / "flac" / (v + ".flac")
    meta = out.with_suffix(".json")
    if out.exists() and meta.exists():
        return json.loads(meta.read_text())
    buf = io.BytesIO(b)
    info = sf.info(buf)
    buf.seek(0)
    if not (
        info.format == "FLAC"
        and 8000 <= info.samplerate <= 128000
        and info.duration <= 12
        and 1 <= info.channels <= 8
    ):
        return {"error": "format"}
    y, sr = sf.read(buf, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        y = resample_poly(y, 16000 // g, sr // g)
    y = y[:160000]
    if len(y) < 144000 or np.max(np.abs(y)) < 1e-4 or not np.isfinite(y).all():
        return {"error": "length_or_silence"}
    sf.write(out, np.clip(y, -1.0, 1.0), 16000, format="FLAC", subtype="PCM_16")
    obj = dict(
        n=len(y),
        rate=int(sr),
        asset_hash=hashlib.sha256(b).hexdigest(),
        hash=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    meta.write_text(json.dumps(obj))
    return obj


TRAIN = [
    ("data/train-00000-of-00009.parquet", 1858900255),
    ("data/train-00001-of-00009.parquet", 1838829174),
    ("data/train-00002-of-00009.parquet", 1928049981),
    ("data/train-00003-of-00009.parquet", 1945539518),
    ("data/train-00004-of-00009.parquet", 1903915325),
    ("data/train-00005-of-00009.parquet", 1875689043),
    ("data/train-00006-of-00009.parquet", 1955747346),
    ("data/train-00007-of-00009.parquet", 1930417977),
    ("data/train-00008-of-00009.parquet", 1923414879),
]


def uri(name):
    return "https://huggingface.co/datasets/" + DS + "/resolve/" + REV + "/" + name


def get(k, left, right):
    file, n = TRAIN[k]
    if not 0 <= left < right <= n or right - left > 25 * 1024**2:
        raise ValueError("range")
    if not hasattr(worker, "s"):
        worker.s = requests.Session()
    for turn in range(8):
        try:
            with worker.s.get(
                uri(file),
                headers={"Range": f"bytes={left}-{right - 1}"},
                stream=True,
                timeout=(16, 65),
            ) as r:
                if r.status_code == 429:
                    time.sleep(max(60, int(r.headers.get("Retry-After", 60))))
                    continue
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers["Content-Range"] != f"bytes {left}-{right - 1}/{n}"
                ):
                    raise ValueError("wrong range")
                data = r.content
                if len(data) != right - left:
                    raise ValueError("short response")
                return data
        except (requests.RequestException, ValueError, KeyError):
            if turn == 7:
                raise RuntimeError("download incomplete") from None
            time.sleep(2**turn)
    raise RuntimeError("server busy")


class IndexFile(io.RawIOBase):
    def __init__(self, size, parts):
        self.size = size
        self.parts = parts
        self.offset = 0

    def tell(self):
        return self.offset

    def seek(self, delta, whence=0):
        self.offset = [0, self.offset, self.size][whence] + delta
        return self.offset

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, n=-1):
        a = self.offset
        b = min(a + n, self.size) if n != -1 else self.size
        self.offset = b
        if b <= a:
            return b""
        for start, z in self.parts:
            if start <= a and b <= start + len(z):
                return z[a - start : b - start]
        raise ValueError("unexpected metadata read", a, b)


def subset(k):
    cache = LOCAL / f"shard_{k}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    size = TRAIN[k][1]
    start = size - 170000
    block = get(k, start, size)
    assert block[-4:] == b"PAR1"
    length = struct.unpack("<I", block[-8:-4])[0]
    root = parse(block[-length - 8 : -8])[0]
    groups = root[4]
    ranges = []
    pages = []
    left = 0
    row = 0
    for group in groups:
        col = group[1][1]
        info = col[3]
        assert info[3] == [b"audio", b"bytes"] and info[4] == 1 and info[12][3] == 0
        first = info.get(11, info[9])
        ranges.append((left, first))
        left = first + info[7]
        i = col[4] - start
        ix = parse(block[i : i + col[5]])[0][1]
        edges = [v[3] for v in ix] + [group[3]]
        dictionary = first, info[9]
        for j, ent in enumerate(ix):
            a, b = ent[1], ent[1] + ent[2]
            batch = edges[j + 1] - edges[j]
            # Dictionary encoding is confined to the first few rows.
            if b - a < 100:
                assert dictionary[0] < dictionary[1]
                a, b = dictionary
                p = edges[j]
                typ = "dictionary"
            else:
                p = 0
                typ = "plain"
            pages.extend(
                [dict(left=a, right=b, typ=typ, id=p + h) for h in range(batch)]
            )
        row += group[3]
    ranges.append(
        (left, group[1][-1][3].get(11, group[1][-1][3][9]) + group[1][-1][3][7])
    )

    def fetch(span):
        a, b = span
        return a, get(k, a, b)

    with ThreadPoolExecutor(5) as pool:
        buf = list(pool.map(fetch, ranges))
    f = IndexFile(size, [(start, block)] + buf)
    pa = pq.ParquetFile(f, pre_buffer=False)
    ids = pa.read(
        columns=["video_id", "human_labels", "events"], use_threads=False
    ).to_pylist()
    assert len(ids) == row == len(pages)
    result = {
        r["video_id"]: dict(page=p, human=r["human_labels"], events=r["events"])
        for r, p in zip(ids, pages, strict=True)
    }
    if len(result) != row:
        raise ValueError("duplicate IDs")
    cache.write_text(json.dumps(result))
    return result


def selected():
    files = population()
    result = {}
    excluded = Counter()
    for k in range(len(TRAIN)):
        for v, r in subset(k).items():
            if v not in files:
                continue
            if any(tune(t) for t in r["human"]):
                excluded["music"] += 1
                continue
            wanted = {(a, b, t) for a, b, t in files[v]["events"] if t in DOG | CAT}
            supported = {
                (round(z["start"], 3), round(z["end"], 3), z["event_name"])
                for z in r["events"]
            }
            if not wanted.intersection(supported):
                excluded["events"] += 1
                continue
            if v in result:
                raise ValueError("duplicate")
            result[v] = dict(
                files[v],
                page=r["page"],
                shard=k,
                dog=any(t in DOG for a, b, t in wanted),
                cat=any(t in CAT for a, b, t in wanted),
            )
        print("shard", k, len(result), excluded, time.strftime("%T"), flush=True)
    (LOCAL / "eligible.json").write_text(json.dumps(result))
    print(
        "eligible",
        len(result),
        sum(r["dog"] for r in result.values()),
        sum(r["cat"] for r in result.values()),
        flush=True,
    )
    return result


def decode(payload, kind):
    h, ptr = parse(payload)
    if h[2] > 25 * 1024**2 or len(payload) - ptr != h[3]:
        raise ValueError("page size")
    raw = pyarrow.Codec("snappy").decompress(payload[ptr:], h[2]).to_pybytes()
    if kind == "plain":
        assert h[1] == 0 and h[5][2] == 0
        num = h[5][1]
        pos = 4 + int.from_bytes(raw[:4], "little")
    else:
        assert h[1] == 2
        num = h[7][1]
        pos = 0
    if not 1 <= num <= 100:
        raise ValueError("row count")
    values = []
    for i in range(num):
        size = int.from_bytes(raw[pos : pos + 4], "little")
        pos += 4
        values.append(memoryview(raw)[pos : pos + size])
        pos += size
    if pos != len(raw):
        raise ValueError("invalid page")
    return values


def do_page(job):
    (k, a, b, kind), todo = job
    needed = [v for v, i in todo if not (LOCAL / "flac" / (v + ".json")).exists()]
    if not needed:
        return Counter({"ok": len(todo)})
    try:
        items = decode(get(k, a, b), kind)
        return Counter(sound(v, items[i]).get("error", "ok") for v, i in todo)
    except (RuntimeError, ValueError, AssertionError, IndexError) as e:
        print("skipped", k, a, type(e).__name__, str(e)[:46], flush=True)
        return Counter({"failed": len(todo)})


def download(corpus, workers):
    (LOCAL / "flac").mkdir(parents=True, exist_ok=True)
    jobs = defaultdict(list)
    for v, m in corpus.items():
        p = m["page"]
        jobs[m["shard"], p["left"], p["right"], p["typ"]].append((v, p["id"]))
    from random import Random

    work = list(jobs.items())
    Random(1133).shuffle(work)
    cnt = Counter()
    with ThreadPoolExecutor(workers) as pool:
        for j, m in enumerate(pool.map(do_page, work)):
            cnt += m
            if j % 40 == 0:
                print("pages", j, len(work), cnt, time.strftime("%T"), flush=True)
    print("received", cnt, flush=True)
    if cnt["failed"]:
        raise RuntimeError("incomplete retrieval")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    corpus = selected()
    if args.audio:
        download(corpus, args.workers)
