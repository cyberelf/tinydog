"""Recompute the published decisions and counts offline with Python's standard library."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
HEADER = ["recording", "source", "frame", "known_overlap", "truth"]
SUPPORT = dict(
    fresh=(997, 997, 18724, 1851),
    no_known_overlap=(922, 922, 17322, 1819),
    test=(345, 84, 3494, 1805),
)


def sha(f):
    with f.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def counts(y, z):
    tp = sum(a * b for a, b in zip(y, z, strict=True))
    fp = sum(z) - tp
    fn = sum(y) - tp
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=p,
        recall=r,
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        both95=min(p, r) >= 0.95,
    )


def aggregate(path, filtered=False):
    with path.open() as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header[:5] == HEADER and len(set(header)) == len(header)
        rows = [list(map(int, row)) for row in reader if not (filtered and int(row[3]))]
    col = tuple(zip(*rows, strict=True))
    assert len(col) == len(header) and all(v in (0, 1) for t in col[3:] for v in t)
    files = {}
    for ix, (r, s, f, h, *_) in enumerate(rows):
        group, flag, ixs = files.setdefault(r, (s, h, []))
        assert s == group and h == flag and f == len(ixs)
        ixs.append(ix)
    g = [v[2] for v in files.values()]
    y = col[4]
    fy = [max(y[j] for j in ix) for ix in g]
    metrics = {}
    for name, z in zip(header[5:], col[5:], strict=True):
        fz = [max(z[j] for j in ix) for ix in g]
        metrics[name] = dict(
            windows=counts(y, z),
            files=counts(fy, fz),
            spurious_windows=sum(
                sum(z[j] for j in ix) for ix, a in zip(g, fy, strict=True) if not a
            ),
        )
    return dict(
        recordings=len(g),
        sources=len(set(col[1])),
        windows=len(y),
        positive=sum(y),
        positive_files=sum(fy),
        metrics=metrics,
    )


def summary():
    out = {}
    for part, support in SUPPORT.items():
        flag = part == "no_known_overlap"
        s = aggregate(R / ("fresh.csv" if flag else part + ".csv"), flag)
        assert (
            tuple(s[k] for k in ["recordings", "sources", "windows", "positive"])
            == support
        )
        out[part] = s
    return out


def show(data):
    for k, s in data.items():
        print(
            k,
            s["recordings"],
            s["windows"],
            s["positive"],
            "TP FP FN P R F1 [negative files / windows]",
        )
        for name, row in s["metrics"].items():
            d = row["windows"]
            print(
                name,
                d["tp"],
                d["fp"],
                d["fn"],
                *(f"{d[m] * 100:.2f}" for m in ("precision", "recall", "f1")),
                row["files"]["fp"],
                row["spurious_windows"],
            )


def verify():
    manifest = json.loads((R / "sealed.json").read_text())
    assert set(manifest["predictions"]) == {"fresh", "test"}
    assert sha(ROOT / "frozen.json") == manifest["lock"]
    meta = json.loads((ROOT / "frozen.json").read_text())
    for k, v in meta["hashes"].items():
        if not k.startswith("models/") or (ROOT / k).is_file():
            assert sha(ROOT / k) == v, k
    m = summary()
    assert json.loads((R / "metrics.json").read_text()) == m
    for k, h in json.loads((R / "digest.json").read_text()).items():
        assert sha(R / k) == h
    show(m)


if __name__ == "__main__":
    verify()
