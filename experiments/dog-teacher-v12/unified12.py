"""Common decision rule when deployment cannot specify a labeling convention."""

import numpy as np
from combine11 import groups
from fit12 import EXTENDED, RES, fit, load
from learning import report, save, training_truth
from shared11 import shared_threshold
from sklearn.model_selection import StratifiedGroupKFold

PARTS = ("cal", "valid")
WEIGHTS = {
    "balanced": {"u12_balanced": 1.0},
    "specific": {"u12_boundary": 1.0},
    "paired": {"u12_balanced": 0.5, "u12_boundary": 0.5},
    "prior": {"u12_balanced": 0.35, "u12_boundary": 0.3, "unified": 0.35},
    "wide": {
        "u12_balanced": 0.5,
        "unified_extra": 0.25,
        "w12_strict": 0.125,
        "b12_transfer": 0.125,
    },
}


def train():
    fit(
        dict(
            name="u12_balanced",
            parts=["room", "strong", "extra", "animal"],
            dev=list(PARTS),
            cols=EXTENDED,
            mode="full",
            scale=dict(strong=1.45, animal=0.65),
        )
    )
    fit(
        dict(
            name="u12_boundary",
            parts=["room", "strong", "animal"],
            dev=list(PARTS),
            cols=["basic", "additional", "skill12", "semantic12"],
            mode="onset",
            scale=dict(strong=1.8, animal=0.28),
        )
    )


def calc(p, weights):
    return sum(load(p, k).astype("d") * v for k, v in weights.items())


def run():
    from fit12 import test

    test("w12_strict", "valid")
    test("b12_transfer", "cal")
    y = [training_truth(p) for p in PARTS]
    axes = [groups(p) for p in PARTS]
    trials = {}
    for k, weights in WEIGHTS.items():
        scores = [calc(p, weights) for p in PARTS]
        cut = shared_threshold(scores, y)
        pred = [[] for p in PARTS]
        for seed in (1223, 1229, 1231):
            z = [np.full_like(s, np.nan) for s in scores]
            for both in zip(
                *[
                    StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
                        s, t, g
                    )
                    for s, t, g in zip(scores, y, axes, strict=True)
                ],
                strict=True,
            ):
                item = shared_threshold(
                    [s[a] for s, (a, b) in zip(scores, both, strict=True)],
                    [s[a] for s, (a, b) in zip(y, both, strict=True)],
                )
                for i, (a, b) in enumerate(both):
                    assert not set(axes[i][a]) & set(axes[i][b])
                    z[i][b] = scores[i][b] - item
            for i, w in enumerate(z):
                assert np.isfinite(w).all()
                pred[i].append(w)
        measures = {
            p: report(t, np.mean(z, axis=0) >= 0)
            for p, t, z in zip(PARTS, y, pred, strict=True)
        }
        q = [
            0.6 * min(r["precision"], r["recall"]) + 0.4 * r["f1"]
            for r in measures.values()
        ]
        trials[k] = dict(
            rule=dict(weights=weights, cut=cut),
            oof=measures,
            rank=0.6 * min(q) + 0.2 * sum(q),
        )
        print(
            k,
            round(cut, 3),
            *[
                "%.2f" % (r[m] * 100)
                for r in measures.values()
                for m in ("precision", "recall", "f1")
            ],
            flush=True,
        )
    primary = max(trials, key=lambda s: trials[s]["rank"])
    save(dict(primary=primary, trials=trials), RES / "unified12.json")


if __name__ == "__main__":
    train()
    run()
