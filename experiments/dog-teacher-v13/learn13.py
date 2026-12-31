"""Training recipes for the availability of several acoustic views.
Partition controls are independent of the feature cache. No evaluation labels are loaded.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from fit12 import boundaries, feature, load
from learning import catfit, display, save, stats
from targets import wins

ROOT = Path(__file__).resolve().parent
M = ROOT / "models"
RES = ROOT / "results"
TRAIN = ("strong", "room", "animal", "extra", "background")
DEV = ("cal", "valid", "weak", "animaldev")
HOUSE = ["room", "extra", "animal"]
ALL = HOUSE + ["background"]
BASE = ["basic", "compact", "additional"]
SIMPLE = ["basic", "additional"]
SEEDS = [(1301, 5, 225), (1303, 6, 270), (1307, 5, 320)]


def read(k):
    return json.loads((RES / (k + ".json")).read_text())


def refs(p):
    if p not in TRAIN + DEV:
        raise ValueError("prohibited split")
    data = json.loads((CACHE / p / "supervision.json").read_text())
    if len(data) != len(index(p)["files"]):
        raise ValueError("source length")
    return data


def truth(p, kind="broad"):
    targets = refs(p)
    if kind in ("dog", "cat", "speech"):
        return np.array(
            [
                kind.capitalize() in r["weak"]
                if p == "weak"
                else bool(r["broad" if kind == "dog" else kind])
                for r in targets
            ]
        )
    if p == "weak":
        raise ValueError("weak clips have no timing references")
    files = index(p)["files"]
    return np.concatenate(
        [wins(t[kind], f[1]) for t, f in zip(targets, files, strict=True)]
    )


def assess(p, z, kind):
    if p not in DEV:
        raise ValueError(p)
    if p == "weak" and kind == "broad":
        g, st = boundaries(p)
        y = truth(p, "dog")
        return dict(
            clip=stats(np.maximum.reduceat(z, st), y),
            spurious=int(((z >= 0) & ~y[g]).sum()),
        )
    return stats(z, truth(p, kind))


def matrix(p, cols):
    return np.column_stack([feature(p, k) for k in cols]).astype("f", copy=False)


def dataset(p, c):
    if p not in TRAIN:
        raise ValueError(p)
    kind = c.get("target", "broad")
    tag = c.get("style", "full")
    y = truth(p, kind)
    g, st = boundaries(p)
    present = truth(p, "dog")
    weight = np.ones(len(y), dtype="f")
    cat = truth(p, "cat")
    if kind in ("cat", "dog"):
        weight *= dict(room=1.0, strong=1.0, animal=0.69, extra=0.36, background=0.53)[
            p
        ]
        if p in ("animal", "background"):
            weight *= np.where(cat & present, 0.35, 1.0)
        if tag == "species":
            weight *= np.where(cat | present, 1.35, 1.0)
        elif tag == "duration":
            t = truth(p, "broad")
            weight *= np.where(
                present, 0.6 + np.add.reduceat(t, st).clip(0, 15) * 0.085, 1.0
            )
        elif tag != "full":
            raise ValueError(tag)
    else:
        if p in ("animal", "background"):
            reliable = truth(p, "bark") | truth(p, "original") | truth(p, "pant")
            weight *= np.where(y & ~reliable, 0.5, 0.80)
            weight *= np.where((cat & present)[g], 0.42, 1)
        weight *= c.get("scale", {}).get(p, 1.0)
        if p == "extra":
            weight *= np.where(y, 1.0, 0.28)
        if tag in ("conditional", "edge", "near", "difficult"):
            weight *= np.where(
                present[g],
                1.0,
                dict(conditional=0.0, edge=0.04, near=0.10, difficult=0.25)[tag],
            )
        if tag in ("edge", "boundary"):
            changed = (g[:-1] == g[1:]) & (y[:-1] != y[1:])
            weight[np.r_[False, changed] | np.r_[changed, False]] *= 2.4
        elif tag == "difficult":
            teacher = np.maximum(
                load(p, "atst")[:, :8].max(1), load(p, "passt")[:, :8].max(1)
            )
            weight[(~y & (teacher > -2.5)) | (y & (teacher < -2.8))] *= 1.7
        elif tag == "strict":
            weight *= np.where(y & ~truth(p, "original"), 0.18, 1.0)
        elif tag not in ("conditional", "near", "full"):
            raise ValueError(tag)
        if c.get("conflict"):
            from robust13 import adjust

            y, weight = adjust(p, c["conflict"], y, weight)
    ok = weight > 0
    x = matrix(p, c["cols"])
    if len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError((p, kind))
    return x[ok], y[ok], weight[ok]


def score_model(tree, x):
    return np.asarray(tree.predict(x, prediction_type="RawFormulaVal", thread_count=2))


def train(c):
    k = c["name"]
    if (RES / (k + ".json")).is_file():
        if read(k)["cfg"] != c:
            raise ValueError(("config changed", k))
        return
    X, y, w = [
        np.concatenate(q)
        for q in zip(*[dataset(p, c) for p in c["parts"]], strict=True)
    ]
    print(k, X.shape, int(y.sum()), time.strftime("%T"), flush=True)
    dev = c["dev"]
    data = {p: matrix(p, c["cols"]) for p in dev}
    goal = c.get("target", "broad")
    paths = []
    outputs = {p: [] for p in dev}
    for seed, depth, it in SEEDS[: c.get("seeds", 3)]:
        model = catfit(X, y, w, seed, depth, it)
        file = f"{k}_{seed}.cbm"
        model.save_model(str(M / file))
        paths.append(file)
        for p, x in data.items():
            outputs[p].append(score_model(model, x))
        display(
            k + " " + str(seed), assess(dev[0], np.mean(outputs[dev[0]], axis=0), goal)
        )
    metrics = {}
    for p, z in outputs.items():
        f = np.mean(z, axis=0).astype("f")
        np.save(CACHE / p / (k + ".npy"), f)
        metrics[p] = assess(p, f, goal)
    save(dict(cfg=c, metrics=metrics, heads=paths), RES / (k + ".json"))


def apply(p, k):
    r = read(k)
    m = matrix(p, r["cfg"]["cols"])
    z = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(M / f)), m)
            for f in r["heads"]
        ],
        axis=0,
    ).astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


def cases():
    result = {}

    def add(name, cols, parts, style="full", target="broad", **options):
        dev = options.pop(
            "dev", ["valid"] if name.startswith("b13_") else ["cal", "weak"]
        )
        result[name] = dict(
            name=name,
            cols=cols,
            parts=parts,
            target=target,
            style=style,
            dev=dev,
            **options,
        )

    for tag, part in [("w", ["room"]), ("b", ["strong"])]:
        for name in ["paired", "res", "station"]:
            col = f"f13_{name}_atst_local"
            add(tag + "13_" + name, BASE + [col], part)
        add(
            tag + "13_trim", ["f13_paired_atst_local", "skill12", "basic"], part, "edge"
        )
        add(tag + "13_ref", BASE, part)
        add(tag + "13_eat", BASE + ["eat13_local"], part)
    add("s13_res", ["scene12", "f13_paired_atst_scene"], ["room"], target="dog")
    add("s13_eat", ["scene12", "eat13_scene"], ["room"], target="dog")
    add("s13_eco", ["scene12", "eat13_combo"], HOUSE, target="dog")
    add("s13_animal", ["scene12", "eat13_scene"], HOUSE, "species", "cat")
    add("w13_patch", ["basic", "additional", "eat13_local"], HOUSE, "near")
    for name, cols, style in [
        ("core", BASE, "full"),
        ("event", SIMPLE + ["skill12"], "conditional"),
        ("near", BASE, "near"),
        ("edge", SIMPLE + ["skill12"], "edge"),
        ("focus", SIMPLE + ["semantic12"], "difficult"),
    ]:
        add("w13_back_" + name, cols, ALL, style, scale={"background": 0.63})
    for name, style in [("back", "full"), ("duration", "duration")]:
        add("s13_" + name, ["scene12"], ALL, style, "dog")
    add("s13_bgcat", ["scene12"], ALL, "species", "cat")
    add("s13_all", ["scene12", "eat13_scene"], ALL, "duration", "dog")
    add("s13_allcat", ["scene12", "eat13_scene"], ALL, "species", "cat")
    add(
        "b13_mixed",
        SIMPLE + ["skill12", "semantic12"],
        ["strong", "animal", "room"],
        "boundary",
        scale={"room": 0.07, "animal": 0.115},
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    for key in a.names:
        train(cases()[key])
