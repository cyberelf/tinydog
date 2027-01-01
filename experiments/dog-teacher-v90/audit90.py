"""Screen candidate clips across all splits before fitting any new decision rule."""

import argparse
import hashlib
import json
from collections import Counter
from math import gcd

import numpy as np
import shared14
import soundfile as sf
import support14
from choose90 import META, digest, save
from fsd90 import CLIPS, LOCAL, RES
from marks14 import STORE, make
from pool62 import COMPARE as OLD
from prepare11 import write_pcm
from scipy.signal import resample_poly

PART = "sounds90"
COMPARE = OLD + ["field71", "species62", "mix24"]


def source():
    items = json.loads(META.read_text())
    aud = json.loads((LOCAL / "audio.json").read_text())
    if (
        digest(items) != json.loads((RES / "selection90.json").read_text())["digest"]
        or digest(aud) != json.loads((RES / "audio90.json").read_text())["digest"]
    ):
        raise ValueError("selection")
    for j, q in enumerate(items):
        name = q["name"]
        path = CLIPS / (name + ".wav")
        x, sr = sf.read(path, dtype="float32")
        if (
            [hashlib.sha256(path.read_bytes()).hexdigest(), sr, len(x)] != aud[name]
            or x.ndim != 1
            or not np.isfinite(x).all()
        ):
            raise ValueError("wave")
        g = gcd(sr, 16000)
        if sr != 16000:
            x = resample_poly(x, 16000 // g, sr // g)
        yield str(j), x.astype("f")


def prepare():
    write_pcm(PART, source())
    make(PART)


def audit():
    rows = json.loads(META.read_text())
    keep = np.ones(len(rows), bool)
    before = shared14.RES, support14.RES
    counts = {}
    try:
        shared14.RES = support14.RES = RES
        for key, parts in [("cross90", COMPARE), ("within90", [PART])]:
            shared14.scan(parts, [PART], key)
            support14.assess(key)
            signals = json.loads((STORE / ("support_" + key + ".json")).read_text())
            affected = set()
            for row in signals:
                if row["b"][0] != PART:
                    raise ValueError("wrong side")
                if row["broad"] or abs(row["ncc"]) >= 0.90:
                    ix = row["b"][1]
                    if row["a"][0] == PART:
                        ix = max(ix, row["a"][1])
                    affected.add(ix)
            counts[key] = len(affected)
            for i in affected:
                keep[i] = False
    finally:
        shared14.RES, support14.RES = before
    group = np.unique([r["source"] for r in rows], return_inverse=True)[1]
    cats = np.array([r["label"] for r in rows])
    dog = cats == "dog"
    # Only weak labels, with raw names and descriptions kept outside the acoustic cache.
    np.savez(LOCAL / "train90.npz", keep=keep, cat=cats, group=group, dog=dog)
    report = dict(
        compared=COMPARE,
        counts=counts,
        original=len(keep),
        excluded=int((~keep).sum()),
        retained=int(keep.sum()),
        dog=int((keep & dog).sum()),
        uploaders=len(set(group[keep])),
        dog_uploaders=len(set(group[keep & dog])),
        classes=dict(Counter(cats[keep].tolist())),
        digest=digest(keep.astype(int).tolist()),
    )
    save(RES / "audit90.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["prepare", "audit"])
    for k in ap.parse_args().steps:
        {"prepare": prepare, "audit": audit}[k]()
