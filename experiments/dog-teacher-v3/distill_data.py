"""Export teacher logits only for training. Prepare the existing ESP32 spectrogram for the student."""

import sys

import numpy as np

from data import ROOT
from fit3 import truth
from inference import Pipeline, combine, config
from student.audio_data import feat
from third import paths

TRAIN = ("train", "room", "mix", "cats", "bg", "extra")
DEV = ("valid", "cal")
EVAL = ("test", "desed", "clips", "fresh")


def content(k, pipe, weights):
    print("preparing", k, flush=True)
    w = np.load(k + "_pcm.npy")
    labs = {}
    mel = []
    if k in TRAIN:
        f = np.load(k + "_beats.npy")
        p = paths(k)
        z = []
        for j in range(0, len(p), 768):
            block = slice(j, j + 768)
            raw = pipe.scores(w[block], p[block], {"beats": f[block]})
            z.append(combine(weights, raw))
        labs = {"score": np.concatenate(z), "time": truth(k)[:, 0].astype("uint8")}
    elif k in DEV:
        labs = {"time": truth(k)[:, 0].astype("uint8")}
    for j in range(0, len(w), 100):
        mel.append(feat(w[j : j + 100]))
    np.save(k + "_edge.npy", np.concatenate(mel))
    print("made", k, len(w), flush=True)
    return labs


def main():
    cfg = config()["single"]
    pipe = Pipeline(cfg["weights"])
    y = []
    z = []
    splits = []
    row = []
    for k in TRAIN + DEV:
        d = content(k, pipe, cfg["weights"])
        if k in TRAIN:
            n = len(d["score"])
            y.append(d["time"])
            z.append(d["score"])
            splits.extend([k] * n)
            row.extend(range(n))
    np.savez_compressed(
        ROOT / "student/results/teacher_train.npz",
        split=splits,
        row=row,
        score=np.concatenate(z),
        cutoff=cfg["threshold"],
        time=np.concatenate(y),
    )


if __name__ == "__main__":
    if "--eval" in sys.argv:
        for k in EVAL:
            content(k, None, None)
    else:
        main()
