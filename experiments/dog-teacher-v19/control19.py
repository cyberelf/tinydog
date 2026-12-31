"""Frozen screening of old heads on continuous dog-human play; never pick cuts here."""

import json
import numpy as np
from cache11 import index
from domain14 import RES as RES14
from events19 import read, TASKS, intervals
from files19 import RES
import learn13
import learner14
from learning import report, save
from targets import wins


def labels(what, layer=3):
    if what not in TASKS:
        raise ValueError(what)
    return np.concatenate(
        [
            wins(intervals(row[layer], TASKS[what], f[1]), f[1])
            for f, row in zip(index("play")["files"], read(), strict=True)
        ]
    )


def assess(z, kind):
    y = labels(kind)
    if len(y) != len(z) or not np.isfinite(z).all():
        raise ValueError("wrong timeline")
    pred = z >= 0
    measures = report(y, pred)
    by = {}
    for k in ("bark", "pant", "growl", "grunt", "human"):
        tag = labels(k)
        alone = (
            tag & ~labels("vocal")
            if k == "pant"
            else tag & ~labels("broad")
            if k == "human"
            else tag
        )
        by[k] = dict(
            total=int(tag.sum()),
            detected=int((tag & pred).sum()),
            subset=int(alone.sum()),
            subset_alerts=int((alone & pred).sum()),
        )
    return dict(target=kind, score=measures, by_type=by)


def run():
    out = {}
    for name, kind, dev, root, fn in [
        ("b13_ref", "vocal", "valid", learn13.RES, learn13.apply),
        ("w14_all", "broad", "cal", RES14, learner14.apply),
    ]:
        q = json.loads((root / (name + ".json")).read_text())
        cut = q["metrics"][dev]["cut"]
        z = fn("play", name)
        out[name] = dict(cut=cut, **assess(z - cut, kind))
        print(name, kind, out[name], flush=True)
    save(out, RES / "transfer19.json")


if __name__ == "__main__":
    run()
