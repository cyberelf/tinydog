"""Only alter a positive decision after disagreement by independent training recipes."""

import argparse
from pathlib import Path

import numpy as np
from data86 import STORE as PREVIOUS
from eval91 import dev, score, views
from fit12 import boundaries
from inputs92 import TMP
from learning import save

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
STAGES = dict(
    fast=["yam", "hidden"],
    medium=["yam", "hidden", "ced", "eat", "aves"],
    full=["yam", "hidden", "ced", "eat", "aves", "wide"],
)


def evidence(q, keys):
    idx = boundaries(q.part)[0]
    with np.load(TMP / f"{q.part}_full_calibrated.npz") as d:

        def get(kind):
            return np.stack(
                [
                    d[k + "_" + kind]
                    for k in ("source", "play", "added", "all", "merged", "hard")
                ]
            )

        window = get("local")
        file = get("file")
    cats = []
    pants = []
    for k in ("play", "all", "added", "hard"):
        with np.load(TMP / f"{q.part}_{k}.npz") as d:
            cats.append(d["scene"][q.mask, 2])
            pants.append(d["window"][q.mask[idx], 3])
    e = views(q.part, q.mask, keys)["ensemble"]
    return window, file, np.mean(cats, 0), np.mean(pants, 0), e


def correct(base, g, window, file, cat, pant, direct, tag=None):
    n = np.bincount(g)
    start = n.cumsum() - n

    def peak(x):
        return np.maximum.reduceat(x, start)

    pos = base >= 0
    many = np.bincount(g, weights=pos) >= 4
    sure = (file.max(0) < -1) & (peak(window.max(0)) < 0)
    conflict = (file.mean(0) < -1) & (peak(window.mean(0)) < 0)
    against = direct[:, 0] < 0
    species = (direct[:, 1] < -0.5) & (cat > 0.0)
    neg = conflict & against
    protected = neg & (peak(pant) < -1.0)
    cases = dict(
        strict=sure,
        external=neg,
        strict_external=sure & against,
        protect_breath=protected,
        cat_conflict=species & conflict,
        cat_external=species & against,
        long_only=neg & many,
    )
    if tag is not None:
        veto = tag < -1.5
        cases.update(
            prior=veto,
            prior_external=veto & against,
            prior_joint=veto & neg,
            prior_strict=veto & sure,
            prior_protected=veto & protected,
            prior_or_cat=(veto & sure) | (species & neg),
        )
    out = {}
    for k, u in cases.items():
        out[k] = np.where(u[g] & pos, -0.01, base)
    # Partial attenuation for uncertain windows only. Do not suppress clear interior support.
    weak = (
        np.minimum(window.mean(0), 0.0).clip(-5, 0) * 0.24
        + np.minimum(file.mean(0), 0.0)[g].clip(-5, 0) * 0.13
    )
    for u, k in [(neg, "joint"), (sure, "strict"), (species, "cat")]:
        out["local_" + k] = np.where(u[g] & pos, base + weak, base)
    return out


def run(stage):
    with np.load(PREVIOUS / "verify.npz") as d:
        prior = d["tags"]
    start = 0
    results = {}
    for q in dev():
        old = q.anchor
        if q.part == "valid":
            tags = None
        else:
            tags = prior[start : start + len(q.label)]
            start += len(tags)
        out = correct(old, q.file, *evidence(q, STAGES[stage]), tags)
        metrics = {}
        for k, x in {"anchor": old, **out}.items():
            z = score(q, x)
            changed = (x >= 0) != (old >= 0)
            if np.any((x >= 0) & (old < 0)):
                raise ValueError("unexpected promotion")
            z.update(changed=int(changed.sum()), affected=len(set(q.file[changed])))
            metrics[k] = z
            m = z.get("windows", z["files"])
            print(
                q.part,
                k,
                m["tp"],
                m["fp"],
                m["fn"],
                z["empty_fp"],
                z["affected"],
                flush=True,
            )
        results[q.part] = metrics
    if start != len(prior):
        raise ValueError("tag count")
    save(results, RES / f"{stage}94.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    run(p.parse_args().stage)
