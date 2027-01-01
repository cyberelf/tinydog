"""Join the sealed V72 repeat to public DESED references and the exact V2 baseline."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from cache11 import index
from count72 import NAMES, check, confusion, summarize
from groups72 import memberships
from lock72 import LOCK, PRIVATE, RAW, RES, SCORES, SEALED, create, sha, verify
from publicdata import PATH
from reserve import SHA
from targets import wins


def unseal():
    verify()
    info = json.loads(SEALED.read_text())
    if info["lock"] != sha(LOCK) or info["scores"] != sha(SCORES):
        raise ValueError("scores")
    with np.load(SCORES, allow_pickle=False) as f:
        if f["lock"].item() != sha(LOCK) or set(f.files) != {
            "lock",
            "home67",
            "home68",
        }:
            raise ValueError("choice")
        pred = {k: f[k] >= 0 for k in NAMES[1:]}
    for k, a in pred.items():
        if (
            a.shape != (info["windows"],)
            or hashlib.sha256(a.tobytes()).hexdigest() != info["decisions"][k]
        ):
            raise ValueError("pred")
    return pred


def truth72():
    if sha(PATH) != SHA:
        raise ValueError("archive checksum")
    events = defaultdict(list)
    with tarfile.open(PATH, "r:gz") as file:
        content = (
            file.extractfile("metadata/eval/public.tsv").read().decode("utf-8-sig")
        )
    for r in csv.DictReader(io.StringIO(content), delimiter="\t"):
        if r["event_label"] != "Dog":
            continue
        a, b = float(r["onset"]), float(r["offset"])
        if not 0 <= a < b:
            raise ValueError("reference timing")
        events[r["filename"]].append((a, b))
    return events


def old(path):
    data = {}
    with path.open() as source:
        for r in csv.DictReader(source):
            key = (r["file"], int(r["offset_samples"]))
            if key in data:
                raise ValueError("repeated window")
            data[key] = (int(r["y"]), int(r["v2_context_recall90_hit"]))
    if len(data) != 13022:
        raise ValueError("V2 size")
    return data


def encode(y):
    return "".join("1" if z else "0" for z in y)


def join(path):
    pred = unseal()
    g, keep, s = memberships()
    if s != json.loads((RES / "groups72.json").read_text()):
        raise ValueError("prior exposure")
    events = truth72()
    before = old(path)
    files = index(RAW)["files"]
    if set(events) - {k for k, *_ in files}:
        raise ValueError("unmatched events")
    rows = []
    times = []
    pos = 0
    for i, (name, n, *_) in enumerate(files):
        intervals = events.get(name, [])
        times.append(intervals)
        label = wins(intervals, n)
        pairs = [before.pop((name, j * 8000)) for j in range(len(label))]
        a, b = zip(*pairs, strict=True)
        if not np.array_equal(label, a):
            raise ValueError(("V2 mismatch", i))
        row = dict(
            truth=encode(label), v2=encode(b), group=int(g[i]), keep=bool(keep[i])
        )
        for k, x in pred.items():
            row[k] = encode(x[pos : pos + len(label)])
        rows.append(row)
        pos += len(label)
    if before or pos != 13022:
        raise ValueError("grid")
    (PRIVATE / "events.json").write_text(json.dumps(times))
    return rows


def scores(a):
    tp, fp, fn, _ = np.moveaxis(a, -1, 0)
    return np.stack(
        [
            tp / np.maximum(tp + fp, 1),
            tp / np.maximum(tp + fn, 1),
            2 * tp / np.maximum(2 * tp + fp + fn, 1),
        ],
        axis=-1,
    )


def boot(rows, draws=20000):
    result = {}
    for part, rr in [("all", rows), ("strict", [r for r in rows if r["keep"]])]:
        ids = np.unique([r["group"] for r in rr], return_inverse=True)[1]
        n = ids.max() + 1
        s = np.zeros((n, len(NAMES), 4), dtype="i")
        for i, r in zip(ids, rr, strict=True):
            s[i] += np.asarray([confusion(r[k], r["truth"]) for k in NAMES])
        rng = np.random.default_rng(7272)
        obs = scores(s.sum(0))
        a = []
        for j in range(0, draws, 200):
            ix = rng.integers(n, size=(min(draws - j, 200), n))
            a.append(scores(s[ix].sum(1)))
        samples = np.concatenate(a)
        d = dict(draws=draws, groups=int(n), seed=7272)
        for l in [0, 1]:
            diff = obs[2] - obs[l]
            lo, hi = np.percentile(samples[:, 2] - samples[:, l], [2.5, 97.5], axis=0)
            d[NAMES[l] + "_to_home68"] = {
                k: dict(difference=float(diff[i]), low=float(lo[i]), high=float(hi[i]))
                for i, k in enumerate(["precision", "recall", "f1"])
            }
        result[part] = d
    return result


def grade(file):
    rows = join(file)
    for name, obj in [
        ("anonymous", rows),
        ("metrics", summarize(rows)),
        ("paired", boot(rows)),
    ]:
        path = RES / (name + "72.json")
        if path.is_file():
            if json.loads(path.read_text()) != obj:
                raise ValueError("results changed")
        else:
            create(path, obj)
    check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", type=Path, required=True)
    grade(ap.parse_args().v2 / "results" / "desed_windows.csv")
