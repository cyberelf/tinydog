"""Matched calibration of Dog2vec probes and event detectors."""

import argparse
import numpy as np
from compare21 import policy, styles
from dog22 import RES
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from clean14 import usable
from cross14 import change


def evaluate(p, name, networks, metric=False):
    voice = p == "valid"
    if metric and not voice:
        raise ValueError("metric scene is vocal-only")
    filekeys = (
        ["v20_" + k for k in ["wav", "yam", "question", "shape"]] if metric else []
    )
    prefix, other = ("v22", "b22") if voice else ("s22", "w22")
    g, st = boundaries(p)
    use = usable(p)[g]
    y = truth(p)
    probes = [prefix + "_dog" + str(i) for i in range(3)]
    timing = [other + "_dog" + str(i) for i in range(3)]
    cases = dict(
        baseline=([], []), file=(probes, []), timing=([], timing), both=(probes, timing)
    )
    for i in range(3):
        cases["tap" + str(i)] = ([probes[i]], [timing[i]])
    if networks:
        for k in networks:
            cases[k] = ([], [k])
            cases[k + "_plus"] = ([k + "_scene"], [k])
        cases["combined"] = ([], networks)
        cases["stack"] = (probes, networks + timing)
    results = {}
    for label, (scene, local) in cases.items():
        z, rule = policy(p, local, filekeys + scene)
        alt = None
        if metric:
            b, alt = policy(p, local + ["b18_chain"], filekeys + scene)
            z = styles(z, b, g, st)["confirmed"]
        if not np.array_equal(use, np.isfinite(z)):
            raise ValueError("missing predictions")
        pred = z[use] >= 0
        if label == "baseline":
            ref = pred
        q = report(y[use], pred)
        c = change(y[use], ref, pred)
        print(
            label,
            q["tp"],
            q["fp"],
            q["fn"],
            "%.2f %.2f %.2f" % (100 * q["precision"], 100 * q["recall"], 100 * q["f1"]),
            list(c.values()),
            flush=True,
        )
        results[label] = dict(
            scene=scene, local=local, score=q, rule=rule, alternate=alt, change=c
        )
    save(dict(voice=voice, branch=metric, results=results), RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("name")
    ap.add_argument("nets", nargs="*")
    ap.add_argument("--metric", action="store_true")
    a = ap.parse_args()
    evaluate(a.part, a.name, a.nets, a.metric)
