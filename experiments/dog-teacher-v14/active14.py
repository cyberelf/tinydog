"""Pick ambiguous training recordings for blind listening.
Model predictions determine the queue only, never the reviewer's decision.
"""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from cache11 import index
from combine11 import primary
from fit12 import boundaries, load
from learning import save
from pseudo12 import EXPERTS


def queue(p):
    if p != "supplement":
        raise ValueError("extra training clips only")
    x = np.column_stack([primary(p, k) for k in EXPERTS]).clip(-6.0, 6.0)
    tag = load(p, "yam")
    speech = load(p, "atst")
    other = load(p, "passt")
    g, st = boundaries(p)
    rows = index(p)["files"]
    intervals = defaultdict(list)
    for i, (path, n, a, b) in enumerate(rows):
        sl = g == i
        if (
            tag[sl, 132].max() > 0.009
            or max(speech[sl, 18].max(), other[sl, 18].max()) > -3.4
            or tag[sl, 27:34].max() > 0.055
        ):
            continue
        z = x[sl]
        votes = z.mean(1)
        gap = np.abs(votes)
        mixed = np.mean(np.abs(z - z.mean(1)[:, None]), 1)
        ambiguity = np.max(np.exp(-gap * 0.7) * (1 + 0.35 * mixed))
        level = (
            "uncertain"
            if ambiguity > 0.40
            else "similar"
            if votes.max() > 0
            else "control"
        )
        h = hashlib.sha256(path.encode()).hexdigest()
        d = dict(index=i, seconds=round(n / 16000, 3), id=h, windows=int(sl.sum()))
        intervals[level].append((ambiguity, h, d))
    out = {}
    for k, items in intervals.items():
        out[k] = [r for rank, h, r in sorted(items, key=lambda i: (-i[0], i[1]))]
    return out


if __name__ == "__main__":
    data = queue("supplement")
    rows = sorted([r for k in data for r in data[k][:220]], key=lambda d: d["id"])
    print(
        {k: len(v) for k, v in data.items()},
        len(rows),
        Counter(int(v["seconds"]) for v in rows).most_common(8),
    )
    save(rows, Path("domain14/active.json"))
