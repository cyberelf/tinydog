"""Sensitivity to grouping, not an independent test. All repeated folds use the same recordings."""

import json

import numpy as np
from bias36 import MODELS, RES, cues, evaluate, variants
from clean14 import usable
from groups14 import merge
from learn13 import truth
from learning import save
from sklearn.model_selection import StratifiedKFold

SEEDS = list(range(3401, 3421))


def assigned(p, seed):
    ok = usable(p)
    y = truth(p, "dog")
    a = np.full(len(y), -2, int)
    idx = np.flatnonzero(ok)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for i, (_, te) in enumerate(cv.split(idx, y[ok])):
        a[idx[te]] = i
    if not np.array_equal(a >= 0, ok):
        raise ValueError("fold assignment")
    return a


def compact(row):
    q = row["total"]
    a = row["weak"]
    return [
        q["tp"],
        q["fp"],
        q["fn"],
        row["empty_fp"],
        a["fp"],
        a["fn"],
        row["negative_windows"],
    ]


def run():
    from rank28 import splits

    data = cues("cal"), cues("weak")
    table, z = evaluate("cal", splits("cal")[0], data)
    with np.load(MODELS / "cal_bias36.npz") as ref:
        if set(z) != set(ref.files):
            raise ValueError("missing comparisons")
        for key, score in z.items():
            if not np.allclose(score, ref[key], equal_nan=True):
                raise ValueError(("primary fit", key))
    if json.loads(json.dumps(table)) != json.loads(
        (RES / "cal_bias36.json").read_text()
    ):
        raise ValueError("primary replay")
    rows = {k: [] for k in variants("cal")}
    for seed in SEEDS:
        folds = merge(assigned("cal", seed), assigned("weak", seed + 100))
        raw, _ = evaluate("cal", folds, data)
        for k, r in raw.items():
            rows[k].append(compact(r))
        print(seed, rows["anchor"][-1], rows["duration_contrast"][-1], flush=True)
    result = {}
    ref = np.array(rows["anchor"])
    for k, v in rows.items():
        arr = np.asarray(v)
        delta = arr - ref
        ok = (delta[:, 0] > 0) & (delta[:, 1] < 0)
        safe = (delta[:, 4:] <= 0).all(1)
        joint = (delta[:, 0] > 0) & (delta[:, 1] < 0) & safe
        result[k] = {
            "mean": arr.mean(0).tolist(),
            "mean_change": delta.mean(0).tolist(),
            "shift_down": int(ok.sum()),
            "weak_no_worse": int(safe.sum()),
            "joint": int(joint.sum()),
            "counts": v,
        }
        print(k, arr.mean(0), int(ok.sum()), int(joint.sum()), flush=True)
    save(
        {
            "seeds": SEEDS,
            "columns": [
                "tp",
                "fp",
                "fn",
                "empty_fp",
                "weak_fp",
                "weak_fn",
                "weak_negative_windows",
            ],
            "results": result,
        },
        RES / "repeat36.json",
    )


if __name__ == "__main__":
    run()
