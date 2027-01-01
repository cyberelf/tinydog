"""Fit on source-disjoint classifier margins, and never on a development target."""

import argparse
import json
import time

import numpy as np
import torch
from chain74 import CASES, MODELS, RES, STORE, Model
from grid55 import assemble, read
from learning import save
from source55 import FAMILIES

ORDER = [
    "independent",
    "duration",
    "transition",
    "scene",
    "complete",
    "sparse",
    "precision",
    "recall",
]
BRANCHES = {"b74": ("b55", ["valid"]), "w74": ("w55", ["cal", "weak"])}


def fit(key):
    label, parts = BRANCHES[key]
    x, a, n, y, c, w = assemble(FAMILIES[label], label)
    if not np.array_equal(c, np.repeat(np.maximum.reduceat(y, n.cumsum() - n), n)):
        print("positive clips can have no complete positive window", flush=True)
    if set(ORDER) != CASES:
        raise ValueError("recipes")
    print(key, x.shape, int(n.max()), time.strftime("%T"), flush=True)
    result = {}
    for case in ORDER:
        dest = MODELS / (key + "_" + case + ".npz")
        if not dest.exists():
            net = Model(x, a, n, case)
            theta, status = net.fit(y, w)
            status.update(rows=len(x), files=len(n), parameters=len(theta))
            np.savez(dest, theta=theta, summary=json.dumps(status))
            del net
        with np.load(dest) as f:
            result[case] = json.loads(f["summary"].item())
        print(key, case, result[case], time.strftime("%T"), flush=True)
    save(result, RES / (key + "_fit.json"))
    for p in parts:
        x, a, n = read(p, label)
        out = {"average": x.mean(1)}
        for case in ORDER:
            with np.load(MODELS / (key + "_" + case + ".npz")) as f:
                out[case] = Model(x, a, n, case).predict(f["theta"])
        np.savez(STORE / (p + ".npz"), **out)
        print("scored", p, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=BRANCHES)
    for z in [MODELS, RES, STORE]:
        z.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    for key in ap.parse_args().keys:
        fit(key)
