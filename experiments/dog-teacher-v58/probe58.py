"""Check the class words individually. Development-split diagnostics only."""

import argparse

import numpy as np
from clean14 import usable
from clock32 import mapping
from contrast58 import average, maxima
from encode58 import read
from fit12 import boundaries
from learn13 import truth
from learning import save
from model58 import PHRASES, RES, UNIQUE
from sklearn.metrics import average_precision_score


def evaluate(p):
    if p not in ("valid", "cal"):
        raise ValueError("development only")
    g, st = boundaries(p)
    owner = mapping(p).owner[:, ::2]
    a = read(p)
    q = truth(p)
    keep = usable(p)[g]
    r = {}
    for k, m in [
        ("average", average(a["cell"], owner)),
        ("peak", maxima(a["cell"], owner)),
        ("scene", a["scene"][np.nonzero(owner)[0]]),
    ]:
        scores = [float(average_precision_score(q[keep], z[keep])) for z in m.T]
        r[k] = {PHRASES[i]: scores[i] for i in UNIQUE}
        if len(r[k]) != 92 or not all(
            abs(scores[i] - r[k][word]) < 1e-6 for i, word in enumerate(PHRASES)
        ):
            raise ValueError("nonunique")
        print(
            k,
            [
                (PHRASES[i], round(scores[i], 3))
                for i in sorted(UNIQUE, key=lambda i: scores[i])[-6:]
            ],
            flush=True,
        )
    save(r, RES / (p + "_probe58.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["cal", "valid"])
    for p in ap.parse_args().parts:
        evaluate(p)
