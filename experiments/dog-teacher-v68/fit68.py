"""Check every held-out score against the full grid evaluator, then fit fixed rules."""

import numpy as np
from clean14 import usable
from learn13 import truth
from learning import report, save
from model68 import RES, Inputs, calibrate, classify
from rank28 import splits


def fit(branch):
    voice = branch == "voice"
    if voice:
        from hybrid51 import CASES, Vocal

        reference = Vocal()
        which = CASES.index((True, False, False, True))
        p = "valid"
        weak = wy = None
    else:
        from home52 import CASES, Family

        which = CASES.index(("anchor", True, False, True))
        reference = Family()
        p = "cal"
        weak = Inputs("weak", branch)
        wy = truth("weak", "dog")
    y = truth(p)
    cy = truth(p, "dog")
    d = Inputs(p, branch)
    scores = []
    largest = 0.0
    for i, (fc, fw) in enumerate(splits(p)):
        z = np.full((len(d.z), len(d.g)), np.nan)
        for j in range(5):
            tr = (fc >= 0) & (fc != j)
            w = None if voice else ((fw >= 0) & (fw != j))
            rule = calibrate(d, cy, y, tr, weak, wy, w)
            check = d.evaluate(rule)
            if voice:
                old = reference.train(tr)[which]
                errors = np.abs(check - old)
            else:
                old = reference.train(tr, w)[which]
                errors = np.abs(np.r_[check[0], weak.evaluate(rule)[0]] - old)
            if not np.isfinite(errors).all() or errors.max() > 1.0e-5:
                raise ValueError(
                    (i, j, errors.max(), np.quantile(errors, [0.5, 0.95, 0.99]))
                )
            largest = max(largest, float(errors.max()))
            held = (fc == j)[d.g]
            z[:, held] = check[:, held]
        scores.append(z)
    ok = usable(p)[d.g]
    z = d.combine(np.mean(scores, 0))
    if not np.array_equal(np.isfinite(z), ok):
        raise ValueError("coverage")
    result = report(y[ok], z[ok] >= 0)
    print(branch, result, largest, flush=True)
    expect = (860, 52, 48) if voice else (740, 109, 111)
    assert tuple(result[k] for k in ("tp", "fp", "fn")) == expect
    rule = calibrate(d, cy, y, usable(p), weak, wy, None if voice else usable("weak"))
    save(rule, RES / (branch + "_rule68.json"))
    if not np.allclose(classify(p, branch), d.combine(d.evaluate(rule)), atol=1.0e-12):
        raise ValueError("persist")
    save(
        dict(oof=result, maximum=largest, folds=len(scores) * 5),
        RES / (branch + "_folds68.json"),
    )


if __name__ == "__main__":
    for k in ("home", "voice"):
        fit(k)
