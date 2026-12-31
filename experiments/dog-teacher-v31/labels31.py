"""Reconstruct subtypes only in training. Validate against all original windows."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from cache11 import CACHE
from cells25 import WIDTH, layout, target
from clean14 import usable
from learn13 import refs, truth
from learning import save
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TRAIN = ["strong", "room", "animal", "extra"]
PARTS = {"b31": ["strong"], "w31": ["room"], "w31more": ["room", "animal", "extra"]}


def bark(path):
    if path is None:
        from prep import rows

        s = next(z for z in rows("sources.csv") if z["path"].endswith("/train.tsv"))
        path = Path(s["path"])
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != s["sha256"]:
                raise ValueError("source")
    if path.name != "train.tsv":
        raise ValueError("only the training annotations may be supplied")
    data = defaultdict(lambda: [[], []])
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = ["dog", "dog_noise"].index(r["event_label"])
            data[r["filename"]][k].append([float(r["onset"]), float(r["offset"])])
    return data


def encode(m, events):
    j = np.arange(m)[:, None]
    a = j / 10.0
    b = (j + np.asarray(WIDTH)[None, :]) / 10.0
    out = np.zeros((m, len(WIDTH)), bool)
    for onset, offset in events:
        out |= (a < offset) & (b > onset)
    return out


def make(p, path):
    if p not in TRAIN:
        raise ValueError("training only")
    raw = refs(p)
    main = target(p)
    files, _n, lengths, start = layout(p)
    ok = usable(p)
    codes = np.zeros((len(main), 3, 4), bool)
    if p == "strong":
        data = bark(path)
        names = ["dog", "dog_noise"]
    else:
        names = ["bark", "rough", "pant", "untyped"]
    counts = np.zeros(4, int)
    all_grid = []
    for i, (name, ns, _, _) in enumerate(files):
        r = raw[i]
        m = lengths[i]
        a = start[i]
        y = main[a : a + m, :3] > 0
        z = codes[a : a + m]
        if p == "strong":
            clean, dirty = data[Path(name).name]
            if not np.array_equal(sorted(clean + dirty), sorted(r["broad"])):
                raise ValueError(("training intervals", i))
            events = [clean, dirty]
        else:
            events = [r[k] for k in names[:3]]
        for j, val in enumerate(events):
            z[:, :, j] = encode(m, val) & y
        if p != "strong":
            z[:, :, 3] = y & ~z[:, :, :3].any(2)
        if not np.array_equal(z.any(2), y):
            raise ValueError("target mismatch")
        ids = 5 * np.arange(len(wins(r["broad"], ns)))
        select = z[ids, 2]
        if ok[i]:
            counts += select.sum(0)
        all_grid.append(select)
    check = np.vstack(all_grid)
    if not np.array_equal(check.any(1), truth(p)):
        raise ValueError("grid")
    keep = np.repeat(ok, [len(a) for a in all_grid])
    stats = {
        "usable_files": int(ok.sum()),
        "labels": names,
        "subtype_positive_windows": counts[: len(names)].tolist(),
        "positive_windows": int(check[keep].any(1).sum()),
        "mixed_windows": int((check[keep].sum(1) > 1).sum()),
        "windows": int(keep.sum()),
    }
    print(p, stats, flush=True)
    save(stats, RES / (p + "_types31.json"))
    np.save(CACHE / p / "types31.npy", codes)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("parts", nargs="+", choices=TRAIN)
    a.add_argument("--train", type=Path)
    args = a.parse_args()
    for p in args.parts:
        make(p, args.train)
