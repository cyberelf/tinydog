"""Audio-only execution shared by one-file inference and sealed benchmark predictions."""

import json

import numpy as np
from apply11 import features
from apply11 import predict as baseline
from cache11 import CACHE
from combine11 import predict as blend
from encode11 import compute_all
from fit12 import ROOT, boundaries, test
from halfgrid import make
from learning import ROOT as V11

TREE = ("s12_", "w12_", "b12_", "u12_")
NEW = (*TREE, "lin12_", "t12_", "r12_", "join12_", "bis12_", "shift12_")


def required(rule):
    kind = rule["kind"]
    if kind == "factor":
        return set(rule["scene"] + rule["local"])
    if kind == "gate":
        return set(rule["scene"]) | set(rule["local"])
    if kind == "blend":
        return set(rule["members"])
    if kind == "common":
        return set(rule["weights"])
    raise ValueError(kind)


def config(k):
    if k.startswith("scene_"):
        _, name, variant = k.split("_")
        return (
            V11,
            "scene_" + name,
            json.loads((V11 / "results" / ("scene_" + name + ".json")).read_text())[
                variant
            ],
        )
    folder = ROOT if k.startswith(NEW) else V11
    return folder, k, json.loads((folder / "results" / (k + ".json")).read_text())


def resources(names):
    wanted = set()
    for k in names:
        base, name, obj = config(k)
        wanted.add(base / "results" / (name + ".json"))
        head = obj.get("heads", [])
        if k.startswith("join12_"):
            head = [f for sub in obj["arms"] for f in sub] + obj["stack"]
        if not head:
            raise ValueError(k)
        for path in head:
            wanted.add(
                base / "models" / (path if isinstance(path, str) else path["file"])
            )
        if any(col.startswith("flex12") for col in obj.get("cfg", {}).get("cols", [])):
            wanted.add(ROOT / "models" / "text12.pt")
    return wanted


def acoustic(p, names, assets, v8, device, already=False):
    if not already:
        compute_all(p, v8, device, assets)
    features(p, ["basic", "compact", "instant", "additional"])
    parts = set()
    cols = set()
    for k in names:
        cfg = config(k)[2].get("cfg", {})
        cols.update(cfg.get("cols", []))
        parts.update(cfg.get("keys", []))
    for s in ["tag", "wide", "repr", "yam"]:
        make(p, s)
    use_ced = (
        ["time", "crops"]
        if "ced" in cols
        else (["time"] if any(k.startswith("ced") for k in cols) else [])
    )
    if any(not (CACHE / p / ("ced_" + s + ".npy")).is_file() for s in use_ced):
        from ced11 import CED, extract

        extract(CED(assets, device), p, use_ced)
    if any(k.startswith("flex12") for k in cols):
        from flex12 import extract

        extract([p], "flex12", assets, device, 6, 4)
    if any(k.startswith("isolate12_") for k in cols):
        from isolate12 import extract

        extract(
            [p],
            ["atst", "passt"] if any("passt" in k for k in cols) else ["atst"],
            device,
        )
    hidden = sorted(parts - {"atst", "passt", "tags"})
    if hidden:
        from representation12 import extract

        pending = [k for k in hidden if not (CACHE / p / (k + ".bin")).is_file()]
        if pending:
            extract([p], pending, assets, device)


def apply(p, k, device):
    if k.startswith(TREE):
        test(k, p)
    elif k.startswith("lin12_"):
        from linear12 import predict

        predict(p, k)
    elif k.startswith(("r12_", "t12_")):
        from tempo12 import predict

        predict(p, k, device)
    elif k.startswith("bis12_"):
        from recur12 import predict

        predict(p, k, device)
    elif k.startswith("shift12_"):
        from shift12 import predict

        predict(p, k)
    elif k.startswith("join12_"):
        from join12 import predict

        predict(p, k)
    else:
        if k.startswith(("legacy_", "peak_", "presence", "event_", "canine")):
            raise ValueError("excluded expert")
        baseline(p, k, device, None)


def score(p, rule):
    k = rule["kind"]
    if k == "factor":
        from factor12 import infer

        return infer(p, rule)
    if k == "gate":
        from devscore12 import infer

        return infer(p, rule)
    if k == "common":
        from unified12 import calc

        return calc(p, rule["weights"]) - rule["cut"]
    if k == "blend":
        return blend(p, rule)
    raise ValueError(k)


def execute(p, rules, assets, v8, device, already=False):
    names = sorted(set().union(*(required(r) for r in rules.values())))
    acoustic(p, names, assets, v8, device, already)
    for k in names:
        apply(p, k, device)
    result = {k: score(p, r) for k, r in rules.items()}
    for k, z in result.items():
        if z.shape != boundaries(p)[0].shape or not np.isfinite(z).all():
            raise ValueError((p, k))
    return result
