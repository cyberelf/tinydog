"""Recreate held-out decisions before exporting one rule for new recordings."""

import json

import numpy as np
import torch
from blend76 import STORE as V76
from boundary78 import RES as V78
from data86 import MODELS as M86
from data86 import STORE as V86
from data86 import acoustic, get
from edges73 import STORE as V73
from grade74 import calibrate, load
from grade75 import load as regions
from learn13 import truth
from learning import report, save, threshold
from lock72 import TAG
from run87 import RES, RULE, home87, time87, verifier, voice87
from verifier86 import predict


def check():
    torch.set_num_threads(2)
    z = np.load(V73 / "oof_valid.npy")
    t = next(calibrate("valid"))[1]
    r = next(calibrate("valid", regions))[1]
    x = time87("valid")
    u = load("valid")
    v = regions("valid")
    for k, d in x.items():
        np.testing.assert_allclose(
            d, (u if k in ("scene", "independent") else v)[k], atol=1e-7, rtol=0.0
        )
    a = voice87(
        z,
        {
            "scene": t["scene"],
            "independent": t["independent"],
            "average": r["average"],
            "main_prior": r["main_prior"],
        },
        dict.fromkeys(x, 0),
    )
    with np.load(V76 / "valid.npz") as f:
        np.testing.assert_allclose(a, f["either"], atol=1e-9, rtol=0.0)
    val = truth("valid")
    out = {"voice": report(val, a >= 0)}
    c = {"voice": {k: float(threshold(d, val)[0]) for k, d in x.items()}}
    hcut = json.loads((V78 / "cuts78.json").read_text())["a"]["final"]["balance"]
    c["home"] = dict(cut=hcut, veto=-1.5)
    d = get()
    with np.load(V86 / "verify.npz") as f:
        s = f["tags"]
    j = 0
    for q in d:
        p = TAG if q.title == "history" else q.title
        with np.load(M86 / "verifier.npz") as f:
            direct = predict(acoustic(p), f)["tags"]
        np.testing.assert_allclose(verifier(p), direct, atol=1e-7, rtol=0.0)
        k = j + len(q.label)
        b = home87(q.base, q.file, s[j:k], -1.5)
        j = k
        if q.y is not None:
            out[q.title] = report(q.y, b >= 0)
        else:
            n = np.bincount(q.file, weights=(b >= 0))
            out[q.title] = report(q.label, n > 0)
            out[q.title]["false_windows"] = int(n[~q.label].sum())
    if j != len(s):
        raise ValueError("length")
    print(out, c, flush=True)
    save(out, RES / "folds87.json")
    save(c, RULE)


if __name__ == "__main__":
    check()
