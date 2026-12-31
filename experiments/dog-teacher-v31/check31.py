"""Compare three matched studies. Split existing dog targets only for diagnostics."""

import argparse
from pathlib import Path

import numpy as np
from cache11 import index
from clean14 import usable
from compare21 import describe, single
from fit12 import boundaries
from labels31 import PARTS, RES, ROOT
from learn13 import truth
from learning import report, save
from prep import anno
from record16 import Record
from record24 import add
from subnet31 import MODES
from targets import wins
from uncertainty19 import run


def cases():
    table = {}
    for prefix in PARTS:
        name = {"b31": "voice31", "w31": "home31", "w31more": "more31"}[prefix]
        p = "valid" if name == "voice31" else "cal"
        v = {k: [prefix + "_" + k] for k in MODES}
        v.update(
            together=[prefix + "_" + k for k in MODES],
            pair=[prefix + "_aux", prefix + "_coupled"],
        )
        table[name] = (p, v)
    return table


def summary(p, name, v):
    scene = (
        ["v20_" + k for k in ["wav", "yam", "question", "shape"]]
        if p == "valid"
        else []
    )
    bump = ["b18_chain"] if scene else []
    describe(p, name, v, scene, bump, RES, details=True)
    y = truth(p)
    good = usable(p)[boundaries(p)[0]]
    if p == "valid":
        data = [anno("valid", tags=[k]) for k in ["dog", "dog_noise"]]
        clean, noisy = [
            np.concatenate(
                [wins(d[Path(f).name], n) for f, n, _, _ in index(p)["files"]]
            )
            for d in data
        ]
        if not np.array_equal(y, clean | noisy):
            raise ValueError("validation subtypes")
        types = {
            "clean_only": clean & ~noisy,
            "noise_only": noisy & ~clean,
            "both": noisy & clean,
        }
    else:
        types = {k: truth(p, k) for k in ("bark", "rough", "pant")}
        types["untyped"] = y & ~np.stack(list(types.values())).any(0)
    if not np.array_equal(np.stack(list(types.values())).any(0) & y, y):
        raise ValueError("positive coverage")
    out = {}
    for k, names in v.items():
        if len(names) != 1:
            continue
        q = single(p, names[0]) >= 0
        detail = {
            t: {
                "positives": int((u & good & y).sum()),
                "missed": int((u & good & y & ~q).sum()),
            }
            for t, u in types.items()
        }
        stat = report(y[good], q[good])
        out[k] = {"total": stat, "subtypes": detail}
        print(
            name,
            k,
            stat["tp"],
            stat["fp"],
            stat["fn"],
            {k: x["missed"] for k, x in detail.items()},
            flush=True,
        )
    save(out, RES / (name + "_details.json"))


def record():
    obj = Record(ROOT)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for k in MODES[1:]:
            pairs.append((p, name + "_base_single", name + "_" + k + "_single"))
        pairs.append((p, name + "_baseline", name + "_together"))
    obj.finish()
    run(ROOT, pairs, "intervals31")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=[*cases(), "record"])
    for key in ap.parse_args().names:
        if key == "record":
            record()
        else:
            p, v = cases()[key]
            summary(p, key, v)
