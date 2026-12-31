"""Persist anonymous changes for all votes and ranking ablations."""

import numpy as np
from agreement28 import FAMILIES, MODELS, ROOT, reference, single, subsets
from record16 import Record
from uncertainty19 import run


def record():
    out = Record(ROOT)
    tasks = []
    for p in ["valid", "cal"]:
        file = p + "_agreement28"
        ok, *_ = subsets(p)
        base = reference(p)
        out.put(p, "reference", base, [file, "baseline"])
        votes = []
        for k, experts in FAMILIES[p].items():
            z = np.stack([single(p, name) for name in experts]).clip(-5.0, 5.0).mean(0)
            out.put(p, "family_" + k, z, [file, "models", k, "score"])
            votes.append(z >= 0)
        total = np.stack(votes).sum(0)
        final = (2 * total > len(votes)) | ((2 * total == len(votes)) & (base >= 0))
        out.put(p, "vote", np.where(ok, 2.0 * final - 1.0, np.nan), [file, "votes"])
        with np.load(MODELS / (p + "_rank28.npz")) as d:
            for k in d.files:
                out.put(p, "rank_" + k, d[k], [p + "_rank28", k, "score"])
        tasks.extend(
            [
                (p, "reference", "vote"),
                (p, "rank_joined", "rank_paired"),
                (p, "rank_joined", "rank_support"),
            ]
        )
    out.finish()
    run(ROOT, tasks, "intervals28")


if __name__ == "__main__":
    record()
