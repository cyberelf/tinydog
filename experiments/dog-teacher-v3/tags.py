"""Small supervised temporal head driven by pretrained AudioSet class logits."""

import sys

import numpy as np

from data import load
from metrics import choose, desc
from third import FIT

MID = [
    "/m/0bt9lr",
    "/m/05tny_",
    "/m/07r_k2n",
    "/m/07qf0zm",
    "/m/07rc7d9",
    "/m/0ghcn6",
    "/t/dd00136",
    "/m/01yrx",
    "/m/07qrkrw",
    "/m/02yds9",
    "/m/09x0r",
    "/m/0jbk",
    "/m/0463cq4",
    "/m/07qz6j3",
]


def pack():
    import torch

    import beats

    w = beats.checkpoint()
    d = torch.load("beats.pt", map_location="cpu", weights_only=True)["label_dict"]
    ids = {k: i for i, k in d.items()}
    print([k for k in MID if k not in ids], flush=True)
    index = [ids[k] for k in MID]
    np.savez(
        FIT / "audioset.npz",
        W=w["predictor.weight"][index].numpy(),
        bias=w["predictor.bias"][index].numpy(),
        index=index,
        mids=MID,
    )


def project(a):
    with np.load(FIT / "audioset.npz") as f:
        W = f["W"]
        b = f["bias"]
    return np.concatenate(
        [a[i : i + 512, :, -1, :].astype("f") @ W.T + b for i in range(0, len(a), 512)]
    )


def prepare(k):
    a = project(np.load(k + "_beats.npy"))
    np.save(k + "_audioset.npy", a)
    if k in ("valid", "cal"):
        y = (
            load("cal", "tags")[:, 0].max(1)
            if k == "cal"
            else load("valid", "time").max(1)
        )
        for i in [0, 1]:
            print(
                k,
                MID[i],
                desc(choose(a[:, :, i].mean(1), y)),
                np.quantile(a[:, :, i], [0, 0.5, 0.9, 1]),
                flush=True,
            )
    else:
        print("prepared", k, len(a), flush=True)


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
    for k in sys.argv[1:]:
        if k != "--pack":
            prepare(k)
