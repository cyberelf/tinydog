"""Train on the play set after the by-dog comparison. Keep the domestic task separate."""

import argparse
import json
import time
import numpy as np
import lightgbm as lgb
from trials23 import RES, MODELS, features, teacher, timeline, model, predict
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import display, stats, save
from compare21 import describe


def configs():
    output = {}
    for kind in ["grid", "added", "rhythm", "old"]:
        for task in ("pant", "broad", "vocal", "grunt", "human"):
            key = "w23_" + kind + "_" + task
            output[key] = dict(input=kind, target=task, key=key)
    return output


def apply(p, key, config=None):
    if config is None:
        config = json.loads((RES / (key + ".json")).read_text())
    c = config["cfg"]
    x = features(p, c["input"])
    raw = np.mean(
        [predict(lgb.Booster(model_file=str(MODELS / q)), x) for q in config["models"]],
        0,
    )
    z = raw.astype("f")
    if c["target"] == "human":
        z = -z
    if not np.isfinite(z).all():
        raise ValueError("invalid prediction")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def train(c):
    key = c["key"]
    path = RES / (key + ".json")
    if path.is_file():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("config changed")
        return
    timeline()
    x = features("play", c["input"])
    y = teacher(c["target"])
    if not y.any():
        raise ValueError("no training events")
    print(key, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    models = []
    for seed, scale in [(2311, 1.0), (2333, 0.35)]:
        w = np.where(y == teacher(c["target"], 2), 1.0, scale)
        z = model(x, y, w, seed)
        f = key + "_" + str(seed) + ".txt"
        z.save_model(str(MODELS / f))
        models.append(f)
    data = dict(cfg=c, models=models, training=dict(n=len(y), pos=int(y.sum())))
    v = apply("cal", key, data)
    g, st = boundaries("cal")
    keep = usable("cal")[g]
    m = stats(v[keep], truth("cal")[keep])
    display(key, m)
    if c["target"] == "pant":
        t = truth("cal", "pant")
        data["pant"] = stats(v[keep], t[keep])
    data["metrics"] = m
    apply("weak", key, data)
    save(data, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+", choices=configs())
    a = ap.parse_args()
    for k in a.keys:
        train(configs()[k])
    variants = {k: [k] for k in a.keys}
    variants["together"] = a.keys
    describe("cal", a.name, variants, dest=RES)
