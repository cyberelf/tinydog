"""Replay all changes against V12 with only the Python standard library."""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OLD = (
    next(
        p for p in [ROOT.parent / "dog-teacher-v12", ROOT.parent / "v12"] if p.is_dir()
    )
    / "results"
)
SUPPORT = {
    "fresh": (997, 997, 18724, 1851),
    "test": (345, 84, 3494, 1805),
    "screened": (922, 922, 17322, 1819),
}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(k):
    return json.loads((RES / (k + "88.json")).read_text())


def reference(p):
    src = OLD / (p + ".csv")
    info = json.loads((OLD / "checksums.json").read_text())
    if hashlib.sha256(src.read_bytes()).hexdigest() != info[src.name]:
        raise ValueError("V12 changed")
    with src.open() as f:
        rows = list(csv.DictReader(f))
    name = "room12" if p == "fresh" else "vocal12"
    return {
        k: [int(r[j]) for r in rows]
        for k, j in zip(
            ["i", "g", "j", "overlap", "y", "v12"],
            ["recording", "source", "frame", "known_overlap", "truth", name],
            strict=True,
        )
    }


def counts(y, z):
    s = Counter(zip(y, z, strict=True))
    if not set(s).issubset({(1, 1), (1, 0), (0, 1), (0, 0)}):
        raise ValueError("binary")
    a, b, c, d = s[1, 1], s[0, 1], s[1, 0], s[0, 0]
    return dict(
        tp=a,
        fp=b,
        fn=c,
        tn=d,
        precision=a / max(1, a + b),
        recall=a / max(1, a + c),
        f1=2 * a / max(1, 2 * a + b + c),
        passed=bool(a > 0 and a >= 19 * b and a >= 19 * c),
    )


def summary(d, part, z):
    use = [i for i, h in enumerate(d["overlap"]) if part != "screened" or not h]
    y = d["y"]
    files = {}
    for j in use:
        row = files.setdefault(d["i"][j], [])
        if d["j"][j] != len(row):
            raise ValueError("order")
        row.append(j)
    groups = set(d["g"][j] for j in use)
    cond = [y[j] for j in use]
    if (len(files), len(groups), len(use), sum(cond)) != SUPPORT[part]:
        raise ValueError("support")
    tracks = list(files.values())
    fy = [max(y[i] for i in row) for row in tracks]
    out = {}
    for k, v in z.items():
        pred = [v[j] for j in use]
        fz = [max(v[i] for i in row) for row in tracks]
        out[k] = {
            "windows": counts(cond, pred),
            "files": counts(fy, fz),
            "empty_fp": sum(
                sum(v[j] for j in row)
                for row, t in zip(tracks, fy, strict=True)
                if not t
            ),
            "missed_fn": sum(
                sum(y[j] for j in row)
                for row, t in zip(tracks, fz, strict=True)
                if not t
            ),
        }
    return out


def rebuild(changes):
    seal = read("seal")
    lock = read("protocol")
    if (
        digest(lock["protocol"]) != seal["id"]
        or seal["id"] != lock["id"]
        or datetime.fromisoformat(lock["at"]) > datetime.fromisoformat(seal["at"])
    ):
        raise ValueError("protocol")
    out = {}
    for p in ("fresh", "test"):
        d = reference(p)
        z = {"v12": d["v12"]}
        exp = seal["predictions"][p]["bits"]
        if sorted(changes[p]) != sorted(exp) or sorted(exp) != sorted(
            lock["protocol"]["other"][p]
        ):
            raise ValueError("choice")
        for k, flip in changes[p].items():
            if sorted(set(flip)) != flip or any(
                i < 0 or i >= len(d["y"]) for i in flip
            ):
                raise ValueError("index")
            a = z["v12"].copy()
            for i in flip:
                a[i] = 1 - a[i]
            if digest(a) != exp[k]:
                raise ValueError("changed bits")
            z[k] = a
        out[p] = summary(d, p, z)
        if p == "fresh":
            out["screened"] = summary(d, "screened", z)
    return out


def check():
    out = rebuild(read("changes"))
    if out != read("metrics"):
        raise ValueError("metric mismatch")
    for p, r in out.items():
        for key, tab in r.items():
            m = tab["windows"]
            print(
                p,
                key,
                m["tp"],
                m["fp"],
                m["fn"],
                round(100 * m["precision"], 2),
                round(100 * m["recall"], 2),
                tab["empty_fp"],
                tab["missed_fn"],
            )


if __name__ == "__main__":
    check()
