"""Predict from immutable acoustic inputs. The inference path never consults reference labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from dense11 import infer as dense
from domain8 import make_features
from halfgrid import make
from learning import ROOT
from scene11 import predict as scene_predict
from scene11 import table as scenes
from sequence11 import inputs
from sequence11 import predict as seq
from shared11 import predict as trees
from tables11 import basic, compact, layout
from tracks11 import event_scores, new_tags


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def features(part, columns):
    base = CACHE / part
    for k in columns:
        path = base / (k + ".npy")
        if path.exists():
            continue
        if k == "basic":
            v = basic(part)
        elif k == "compact":
            v = compact(part)
        elif k == "additional":
            v = new_tags(part)
        elif k == "instant":
            g = layout(index(part)["files"])[0]
            v = make_features(
                g,
                *[
                    np.load(base / (q + ".npy"))
                    for q in ["atst", "passt", "mn10", "mn40", "yam"]
                ],
            )
        elif k == "ced":
            from ced11 import table

            v = table(part)
        else:
            raise ValueError(k)
        if not np.isfinite(v).all():
            raise ValueError(k)
        np.save(path, v.astype("f"))


def scene(part, kind, mode="curated"):
    conf = read("scene_" + kind)[mode]
    data = scenes(part, kind)
    heads = [
        CatBoostClassifier().load_model(str(ROOT / "models" / k)) for k in conf["heads"]
    ]
    return scene_predict(data, heads)


def predict(part, key, device, old):
    base = CACHE / part
    if key.startswith("legacy_"):
        if not (base / "legacy.npz").exists():
            raise ValueError("missing V6/8 reference predictions")
        return
    path = base / (key + ".npy")
    if path.exists():
        return
    if key.startswith("peak_"):
        prefix = key[5:]
        if not (base / ("event_" + prefix + ".npy")).exists():
            event_scores(part, prefix, old)
        return
    if key.startswith("scene_"):
        _, kind, mode = key.split("_")
        v = scene(part, kind, mode)
    else:
        cfg = read(key)
        if key.startswith("seq_"):
            src = cfg["cfg"]["sources"]
            for s in src:
                make(part, s)
            x = inputs(part, src)
            v = np.mean([seq(ROOT / "models" / h, x) for h in cfg["heads"]], 0)
        elif key.startswith("dense_"):
            v = dense(part, cfg, device)
        elif "cols" in cfg["cfg"]:
            features(part, cfg["cfg"]["cols"])
            v = trees(cfg, part)
        else:
            raise ValueError(key)
    if not np.isfinite(v).all():
        raise ValueError(key)
    np.save(path, v)


def prep(part, v10, branch):
    import time

    features(part, ["basic", "compact", "instant", "additional"])
    for kind in ("tag", "wide", "repr", "yam"):
        make(part, kind)
    print("tables prepared", part, time.strftime("%T"), flush=True)
    for name in [
        "scene_mobile_curated",
        "scene_full_curated",
        "scene_full_cats",
        "peak_" + branch,
    ]:
        predict(part, name, "cpu", v10)
        print(part, name, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+")
    p.add_argument("--v10", type=Path, default=ROOT.parent / "dog-teacher-v10")
    p.add_argument("--branch", choices=["strong", "room"])
    a = p.parse_args()
    torch.set_num_threads(2)
    for part in a.parts:
        prep(
            part, a.v10, a.branch or ("strong" if part in ("test", "valid") else "room")
        )
