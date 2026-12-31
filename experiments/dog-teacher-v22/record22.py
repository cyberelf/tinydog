"""Rebuild selected checkpoint and scene combinations using fixed grouped folds."""

import json

from check22 import RES, boundaries, policy, styles
from record16 import Record
from uncertainty19 import run


def record():
    out = Record(RES.parent)
    for name in ["densehome22", "densevoice22", "denseplain22"]:
        meta = json.loads((RES / (name + ".json")).read_text())
        p = "valid" if meta["voice"] else "cal"
        extra = (
            ["v20_" + k for k in ("wav", "yam", "question", "shape")]
            if meta["branch"]
            else []
        )
        for tag, d in meta["results"].items():
            if tag in ["tap0", "tap1", "baseline"]:
                continue
            scene = extra + d["scene"]
            local = d["local"]
            q = policy(p, local, scene)[0]
            if extra:
                b = policy(p, local + ["b18_chain"], scene)[0]
                q = styles(q, b, *boundaries(p))["confirmed"]
            out.put(p, name + "_" + tag, q, [name, "results", tag, "score"])
    out.finish()
    run(
        RES.parent,
        [
            ("valid", "base", "densevoice22_b22_pair_plus"),
            ("valid", "base", "densevoice22_tap2"),
            ("cal", "base", "densehome22_combined"),
        ],
        "intervals22",
    )


if __name__ == "__main__":
    record()
