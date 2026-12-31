"""Learn joint per-frame features instead of averaging separate models' final decisions."""

import numpy as np
import torch
from train4 import feats, fit, metadata, refs


def joint_data(sets):
    recs = [metadata(s) for s in sets]
    n = sum(len(d["paths"]) for d in recs)
    h = feats("atst", "train").shape[-1]
    x = torch.empty((n, 250, 2 * h), dtype=torch.float16)
    start = offset = 0
    ix = []
    labs = []
    groups = {}
    lengths = []
    for k, d in zip(sets, recs):
        n = len(d["paths"])
        for j, enc in enumerate(("atst", "passt")):
            x[offset : offset + n, :, j * h : (j + 1) * h].numpy()[:] = np.array(
                feats(enc, k)
            )
        ix.append(d["ix"] + np.array([offset, 0, 0]))
        labs.append(d["frames"])
        lengths.append(d["lengths"])
        groups[k] = np.arange(start, start + len(d["ix"]))
        start += len(d["ix"])
        offset += n
    return x, np.concatenate(ix), np.concatenate(labs), np.concatenate(lengths), groups


if __name__ == "__main__":
    torch.set_num_threads(4)
    dev = joint_data(["valid"])[0], metadata("valid"), refs("valid")[0]
    train = joint_data(["train", "room", "gain", "mix", "cats", "extra"])
    for k, seed in (("bark", 772), ("multi", 311), ("target", 418)):
        fit("joint", k, train, dev, seed=seed)
