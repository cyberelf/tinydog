"""Change only the recording-level filter, keeping the window models fixed."""

import argparse

import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from agreement28 import reference, subsets
from clean14 import usable
from compare21 import policy
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from record16 import Record
from scene61 import RES, ROOT, STYLES
from switch18 import styles
from uncertainty19 import run


def compare(p, branches, rec=None, *, extra=None, dest=RES, version=61):
    home = p == "cal"
    tag = ("home" if home else "voice") + str(version)
    ok, y, g, st, flags = subsets(p)
    if home:
        data = fold_data()
        h, ss = boundaries("weak")
        active = usable("weak")
        t = truth("weak", "dog")
    method = {"anchor": []}
    for b in branches:
        for k in STYLES:
            method[b + "_" + k] = [b + "_" + k]
        method[b + "_mean"] = [
            b + "_" + k for k in ("labels", "dense", "tree", "paired")
        ]
    if len(branches) > 1:
        method["joint"] = sum([method[b + "_mean"] for b in branches], [])
    if extra:
        if set(extra) & set(method):
            raise ValueError("duplicate column")
        method.update(extra)
    output = {}
    track = {}
    for name, names in method.items():
        if home:
            bank = {}
            evaluate(FILE + names, TIME + TIMES["full"], data, capture=bank)
            z, r, _ = bank["conditional_bounded"]
            peak = np.maximum.reduceat(r, ss)
        else:
            keys = ["v20_" + k for k in ["wav", "yam", "question", "shape"]] + names
            z = styles(
                policy(p, [], keys)[0], policy(p, ["b18_chain"], keys)[0], g, st
            )["confirmed"]
        if name == "anchor":
            np.testing.assert_allclose(z, reference(p), atol=1e-6, equal_nan=True)
        q = report(y[ok], z[ok] >= 0)
        bad = (y != (z >= 0)) & ok
        out = {"total": q, "types": {k: int((bad & m).sum()) for k, m in flags.items()}}
        if sum(out["types"].values()) != q["fp"] + q["fn"]:
            raise ValueError("counts")
        track[name] = {p: z}
        if home:
            out.update(
                weak=report(t[active], peak[active] >= 0),
                negative_windows=int(((r >= 0) & (active & ~t)[h]).sum()),
            )
            track[name]["weak"] = peak
        output[name] = out
        print(
            p,
            name,
            q["tp"],
            q["fp"],
            q["fn"],
            out["types"]["empty"],
            out.get("negative_windows", ""),
            flush=True,
        )
    save({"results": output}, dest / (tag + ".json"))
    if rec is not None:
        for name, scores in track.items():
            for part, z in scores.items():
                rec.put(
                    part,
                    name,
                    z,
                    [tag, "results", name, "weak" if part == "weak" else "total"],
                )
    return list(method)


def verify():
    out = Record(ROOT)
    pairs = []
    for p, keys in [("valid", ["v61"]), ("cal", ["h61", "s61"])]:
        choices = compare(p, keys, out)
        pairs.extend(
            (part, "anchor", k)
            for k in choices[1:]
            for part in ([p, "weak"] if p == "cal" else [p])
        )
    out.finish()
    run(ROOT, pairs, "intervals61")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=("valid", "cal", "room", "record"))
    for p in ap.parse_args().steps:
        if p == "record":
            verify()
        elif p == "valid":
            compare(p, ["v61"])
        elif p == "room":
            compare("cal", ["h61"])
        else:
            compare("cal", ["h61", "s61"])
