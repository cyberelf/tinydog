"""Paired group bootstrap for fixed out-of-fold predictions.
A descriptive conditional interval, without fitting or re-selecting candidates.
"""

import json
from pathlib import Path

import numpy as np
from clean14 import usable
from combine11 import groups
from fit12 import boundaries
from groups14 import PATH
from learning import save
from paired16 import rows


def groups_for(p):
    if p == "valid":
        return groups(p)
    if p not in {"weak", "cal"}:
        raise ValueError("development only")
    ok = usable(p)
    grp = np.arange(len(ok))
    for linked in json.loads(PATH.read_text())["pairs"]:
        first = None
        for key, i in linked:
            if key != p:
                continue
            if first is None:
                first = i
            grp[i] = first
    if p == "weak":
        return grp[ok]
    g = boundaries(p)[0]
    return grp[g][ok[g]]


def metrics(a):
    tp, fp, fn = a.T
    return np.column_stack(
        [
            tp / np.maximum(1, tp + fp),
            tp / np.maximum(1, tp + fn),
            2 * tp / np.maximum(1, 2 * tp + fp + fn),
        ]
    )


def contrast(root, p, left, right, n=20000):
    y, base, sha = rows(p)
    raw = json.loads((root / "results" / "paired.json").read_text())[p]
    if sha != raw["sha256"]:
        raise ValueError("paired input mismatch")
    y = np.asarray(y, bool)
    a = groups_for(p)
    if len(a) != len(y):
        raise ValueError("group mismatch")
    # Preserve first occurrence across platforms; never save the underlying identifiers.
    ids = {}
    g = np.array([ids.setdefault(i, len(ids)) for i in a])

    def counts(k):
        q = np.array(base, bool)
        if k != "base":
            f = raw["changes"][k]["flip"]
            if f:
                q[f] = ~q[f]
        return np.column_stack(
            [
                np.bincount(g, weights=w, minlength=len(ids)).astype(int)
                for w in [q & y, q & ~y, ~q & y]
            ]
        )

    x = counts(left)
    z = counts(right)
    rng = np.random.default_rng(1921)
    diff = []
    for k in range(0, n, 250):
        ix = rng.integers(0, len(ids), size=(min(250, n - k), len(ids)))
        diff.append(metrics(z[ix].sum(1)) - metrics(x[ix].sum(1)))
    delta = np.vstack(diff)
    observed = metrics(z.sum(0, keepdims=True)) - metrics(x.sum(0, keepdims=True))
    unit = ["precision", "recall", "f1"]
    out = dict(
        part=p,
        left=left,
        right=right,
        groups=len(ids),
        draws=n,
        changed_groups=int(np.any(x != z, axis=1).sum()),
        differences={},
    )
    for j, k in enumerate(unit):
        out["differences"][k] = dict(
            point=float(observed[0, j]),
            percentile95=np.quantile(delta[:, j], [0.025, 0.975]).tolist(),
        )
    print(
        p,
        left,
        right,
        len(ids),
        np.round(
            100 * np.r_[observed[0, 2], np.quantile(delta[:, 2], [0.025, 0.975])], 3
        ),
        flush=True,
    )
    return out


def run(root, items, name):
    save([contrast(root, *q) for q in items], root / "results" / (name + ".json"))


if __name__ == "__main__":
    run(
        Path(__file__).resolve().parent,
        [
            ("cal", "w19_ref_plain", "w19_review_plain"),
            ("cal", "base", "w19_review_plain"),
            ("weak", "base", "w19_review_plain"),
            ("cal", "w19_ref_added", "w19_review_added"),
        ],
        "intervals19",
    )
