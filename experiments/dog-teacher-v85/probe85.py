"""Same supervised readouts and audio for Whisper-small and AF-Whisper."""

import argparse
import time
from pathlib import Path

import numpy as np
from asset85 import MODELS, RES
from cells25 import layout
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import save
from probe82 import repr82, train, values
from sklearn.metrics import average_precision_score, roc_auc_score

TMP = Path("local85")
ENCODERS = {"small": 768, "af": 1280}


def data(p, kind):
    if kind == "af":
        from encode85 import matrix
    elif kind == "small":
        from encode29 import matrix
    else:
        raise ValueError("unknown encoder")
    return matrix(p)


def rows(p):
    g, st = boundaries(p)
    ln = layout(p)[2]
    if len(st) != len(ln) or not (ln > 0).all():
        raise ValueError("alignment")
    return np.arange(len(st)), ln, np.ones(len(g), bool), g, np.arange(len(g)) - st[g]


def labels(p, mode):
    if p not in ("strong", "valid"):
        raise ValueError("only training or development")
    g = boundaries(p)[0]
    ok = usable(p)
    return (truth(p), ok[g]) if mode == "window" else (truth(p, "dog"), ok)


def process(p, kind, fit=False):
    if fit and p != "strong":
        raise ValueError("no training on target")
    h = rows(p)
    d = data(p, kind)
    width = ENCODERS[kind]
    if d.shape[1] != 4 * width:
        raise ValueError("unexpected dimensions")
    out = {"scene": [], "window": []}
    for j in range(4):
        desc = repr82(h, d[:, width * j : width * (j + 1)])
        for key, x in desc.items():
            name = f"{kind}_{j}_{key}"
            path = MODELS / (name + ".npz")
            if fit:
                y, ok = labels(p, key)
                if not path.exists():
                    c = train(x[ok], y[ok])
                    buf = path.with_suffix(".tmp.npz")
                    np.savez(buf, **c)
                    buf.replace(path)
                    with np.load(path) as f:
                        np.testing.assert_allclose(
                            values(x, f), values(x, c), atol=1e-10, rtol=0
                        )
            with np.load(path) as f:
                out[key].append(values(x, f))
        print(p, kind, j, time.strftime("%T"), flush=True)
    return {k: np.column_stack(z) for k, z in out.items()}


def fit_one(kind):
    process("strong", kind, True)
    a = process("valid", kind)
    result = {}
    for key, r in a.items():
        y, ok = labels("valid", key)
        yt, m = labels("strong", key)
        assert ok.all()

        def metric(v):
            return dict(
                ap=float(average_precision_score(y, v)), auc=float(roc_auc_score(y, v))
            )

        result[key] = dict(
            train=int(m.sum()),
            train_positive=int(yt[m].sum()),
            total=len(y),
            positive=int(y.sum()),
            mean=metric(r.mean(1)),
            layers=[metric(z) for z in r.T],
        )
        print(kind, key, result[key], time.strftime("%T"), flush=True)
    save(result, RES / (kind + "85.json"))
    TMP.mkdir(exist_ok=True)
    np.savez(TMP / (kind + ".npz"), **a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("encoders", nargs="+", choices=ENCODERS)
    for e in ap.parse_args().encoders:
        fit_one(e)
