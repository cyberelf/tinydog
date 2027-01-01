"""Evaluate the historical fixed V12 control and its calibrated development variants."""

import json

import numpy as np
from count72 import RES as BACK
from folds78 import archive, fetch, group_ci, log, metric, write
from lock72 import SCORES, sha
from old84 import LOCAL, RES
from tune78 import SEEDS, cuts, cv


def full():
    rows = json.loads((BACK / "anonymous72.json").read_text())
    y = np.array([v == "1" for r in rows for v in r["truth"]])
    ref = LOCAL / "room12.npy"
    if json.loads((RES / "control84.json").read_text())["cache"] != sha(ref):
        raise ValueError("control")
    old = np.load(ref)
    with np.load(SCORES) as f:
        scores = dict(old=old, a=f["home67"], b=f["home68"])
    result = {k: metric(y, z) for k, z in scores.items()}
    for k, v in result.items():
        log(k, v)
    write(RES / "all84.json", result)
    rows = []
    pos = 0
    for r in json.loads((BACK / "anonymous72.json").read_text()):
        n = len(r["truth"])
        rows.append("".join("1" if v >= 0 else "0" for v in old[pos : pos + n]))
        pos += n
    assert pos == len(y)
    write(RES / "old84.json", rows)
    return old


def run():
    d = fetch()
    old = full()[d.keep]
    models = {
        "old": old,
        "a": d.a,
        "b": d.b,
        "two": 0.5 * old + 0.5 * d.a,
        "small": 0.2 * old + 0.8 * d.a,
        "three": (old + d.a + d.b) / 3,
    }
    params = {}
    allz = {}
    out = {}
    for key, z in models.items():
        allz[key] = z
        out[key] = dict(metrics=metric(d.y, z))
        log(key, out[key]["metrics"])
        table, splits = cv(d, z)
        params[key] = dict(final=cuts(d.y, z), folds=splits)
        for name, q in table.items():
            tag = key + "_" + name
            by = [metric(d.y, u) for u in q]
            allz[tag] = np.median(q, 0)
            r = metric(d.y, allz[tag])
            out[tag] = dict(metrics=r, by_seed=by, passing=sum(t["passed"] for t in by))
            log(tag, r)
    with np.load("local78/margins78.npz") as original:
        for k in ["a_balance", "b_balance", "a", "b"]:
            np.testing.assert_array_equal(allz[k], original[k])
    archive(d, allz, 84, RES, LOCAL)
    write(RES / "metrics84.json", dict(models=out, seeds=SEEDS, primary="old"))
    write(RES / "cuts84.json", params)
    write(
        RES / "paired84.json",
        {k: group_ci(d, d.b, allz[k]) for k in ["old", "old_balance", "two_balance"]},
    )


if __name__ == "__main__":
    run()
