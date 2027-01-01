"""Re-extract off-grid examples only from the training partitions."""

import ctypes

import numpy as np
from prepare import CACHE, EXP, TRAIN, WORK, clips, load
from splitfeat import encode


def augment(p, offset, encoder=encode):
    assert p in TRAIN and 0 < offset < 8000
    name = p + str(offset)
    lib = ctypes.CDLL(str(WORK / "mel.so"))
    lib.extract.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    omit = set(load(EXP / "dog-teacher-v14/results/clean14.json")["strict"][p])
    truth = load(CACHE / p / "supervision.json")
    xs, targets, ids = [], [], []
    for i, raw in enumerate(clips(p)):
        if i in omit:
            continue
        x = raw[offset:]
        length = len(x) // 8000 - 1
        if length <= 0:
            continue
        vals = np.empty((length, 96, 64), "i1")
        assert lib.extract(x.ctypes.data, len(x), vals.ctypes.data) == length
        t = np.arange(length)[:, None] / 2 + offset / 16000 + np.arange(6)[None, :] / 6
        hit = np.zeros(t.shape, bool)
        for a, b in truth[i]["broad"]:
            hit |= (a < t + 1 / 6) & (b > t)
        xs.append(vals)
        targets.append(np.column_stack([hit.any(1), hit]).astype("f"))
        ids.append(np.full(length, i, "i"))
    np.save(WORK / f"{name}.npy", np.vstack(xs))
    np.savez(WORK / f"{name}_labels.npz", ids=np.concatenate(ids), y=np.vstack(targets))
    encoder(name)


if __name__ == "__main__":
    for part in TRAIN:
        augment(part, 4000)
