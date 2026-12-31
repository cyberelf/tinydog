"""Measure a single yes/no prompt at recording level, distinct from the window target."""

import numpy as np
from assets16 import RES
from cache11 import CACHE
from aggregate14 import fold_data
from combine11 import groups
from fit12 import boundaries
from learn13 import truth
from learning import report, stats, threshold, save
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score


def compare(p, name):
    y = truth(p, "dog")
    z = np.load(CACHE / p / ("tag16_" + name + ".npy"))
    if z.shape != y.shape or not np.isfinite(z).all():
        raise ValueError("invalid scores")
    if p == "valid":
        chan = groups(p)[boundaries(p)[1]]
        keep = np.ones(len(y), bool)
        splits = [
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(
                z[:, None], y, chan
            )
            for s in [1203, 1213, 1217]
        ]
    elif p == "cal":
        fc = fold_data()[-2]
        keep = fc >= 0
        splits = [
            [(np.where((fc != i) & keep)[0], np.where(fc == i)[0]) for i in range(5)]
        ]
    else:
        raise ValueError("development only")
    bank = []
    for folds in splits:
        oof = np.full(len(y), np.nan)
        for tr, held in folds:
            cut = threshold(z[tr], y[tr])[0]
            oof[held] = z[held] - cut
        if not np.array_equal(np.isfinite(oof), keep):
            raise ValueError("missing predictions")
        bank.append(oof)
    out = dict(
        files=int(keep.sum()),
        positive=int(y[keep].sum()),
        raw=report(y[keep], z[keep] >= 0),
        oof=report(y[keep], np.mean(bank, axis=0)[keep] >= 0),
        ap=float(average_precision_score(y[keep], z[keep])),
        calibrated_on_same=stats(z[keep], y[keep]),
    )
    print(p, out, flush=True)
    return out


if __name__ == "__main__":
    save({p: compare(p, "broad") for p in ("valid", "cal")}, RES / "file16.json")
