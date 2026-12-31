"""Freeze the search on developer data, then sign score vectors before joining references."""

import sys
from datetime import UTC, datetime

import numpy as np
import torch
from audio4 import ROOT, R, digest, dump, loadjson
from decision import Decision, pick
from evidence import cache, load_models
from prep import metadata


def fit():
    for k in ["test", "fresh"]:
        if (R / (k + "_evidence.npz")).exists():
            raise RuntimeError("Use a clean output directory")
    nets = load_models()
    for k in ("valid", "cal"):
        cache(k, nets)
    pick()
    dump(
        R / "frozen.json",
        {
            "time": datetime.now(UTC).isoformat(),
            "selection": digest(ROOT / "selection.json"),
            "code": {
                p.name: digest(p)
                for p in ROOT.glob("*.py")
                if p.name
                in [
                    "train.py",
                    "decision.py",
                    "evidence.py",
                    "trees.py",
                    "decoder.py",
                    "specialist.py",
                    "sound.py",
                    "encode.py",
                    "freeze.py",
                ]
            },
        },
        exclusive=True,
    )


def score():
    seal = loadjson(R / "frozen.json")
    assert seal["selection"] == digest(ROOT / "selection.json")
    for k, h in seal["code"].items():
        assert digest(ROOT / k) == h
    net = Decision()
    nets = load_models()
    scores = {}
    for k in ("test", "fresh"):
        cache(k, nets)
        a = dict(np.load(R / (k + "_evidence.npz")))
        z = net.predict(a)
        d = metadata(k)
        assert len(d["frames"]) == 0
        r, _s, off = d["ix"].T
        z.update(
            paths=d["paths"][r],
            groups=d["group"][r],
            offsets=off,
            chunk=r,
            v4=a["v4"],
            v5=a["v5"],
        )
        p = R / (k + "_scores.npz")
        np.savez_compressed(p, **z)
        scores[k] = digest(p)
    dump(
        R / "predictions.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "scores": scores,
            "selection": digest(ROOT / "selection.json"),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    {"fit": fit, "score": score}[sys.argv[1]]()
