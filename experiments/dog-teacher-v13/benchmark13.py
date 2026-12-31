"""Auxiliary development set. Longitudinal timing checks conditional on dog presence."""

import argparse
from pathlib import Path

import numpy as np
import torch
from factor12 import FILE, TIME, infer
from fit12 import boundaries, load
from learn13 import RES, truth
from learning import report, save, stats
from run12 import acoustic, apply
from seal12 import select


def basic(device, assets, v8):
    p = "animaldev"
    keys = sorted(set(FILE + TIME))
    acoustic(p, keys, assets, v8, device, already=True)
    for k in keys:
        print(k, flush=True)
        apply(p, k, device)
    reference = truth(p)
    scene = truth(p, "dog")
    g, st = boundaries(p)
    z = infer(p, select("factor12", "voice12")[0]["room12"])
    summary = {}
    for label, q in [("all", np.ones(len(z), bool)), ("conditional", scene[g])]:
        summary[label] = dict(
            primary=report(reference[q], z[q] >= 0),
            single={k: stats(load(p, k)[q], reference[q]) for k in TIME},
        )
        print(label, summary[label]["primary"])
    summary["scene"] = report(scene, np.maximum.reduceat(z, st) >= 0)
    print("scene", summary["scene"])
    save(summary, RES / "v12_animaldev.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(3)
    basic(a.device, a.assets, a.v8)
