"""Prepare train and development sources without consulting held-out annotations."""

import sys

import prep
from audio4 import R, loadjson, sig


def real():
    targets = {
        k["path"]: k
        for k in prep.rows("partitions.csv")
        if k["split"] in ("room", "cal")
    }
    targets.update(
        {
            a["path"]: dict(a, video=a["path"][1:12], split="extra")
            for a in loadjson(R / "extra_sources.json")
        }
    )
    dest = {p: prep.Store(p) for p in ["cal", "room", "extra"]}
    labels = prep.anno("room")
    for name, w in prep.home("real"):
        if name not in targets:
            continue
        a = targets.pop(name)
        assert sig(w) == a["sha256"]
        if a["split"] == "extra":
            assert not labels[name]
        dest[a["split"]].add(name, a["video"], w, labels[name])
    assert not targets
    for m in dest.values():
        m.finish()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "real":
            real()
        elif k == "fresh":
            prep.domestic(k)
        else:
            prep.bark(k)
