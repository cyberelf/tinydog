"""Additional decision grids using only training annotations, focusing on onset and offset boundaries."""

import sys
from pathlib import Path

import numpy as np
import torch
from audio4 import HOP, SR, R, dump
from prep import anno, coverage, metadata
from targets import refs
from train4 import data, feats, fit


def extra_grid(d):
    x, ix, y, lengths, groups = d
    ix_parts = [ix.astype("float64")]
    truth = [y]
    off = 0
    start = len(ix)
    counts = {}
    for k in ("train", "room"):
        a = metadata(k)
        events = anno(k)
        source_offset = {j: int(b - i * HOP) for j, i, b in a["ix"]}
        new = []
        labels = []
        margins = []
        for i, p in enumerate(a["paths"]):
            begin = source_offset[i]
            lab = events[Path(p).name]
            if not lab:
                continue
            for j in range(0, a["lengths"][i] - SR + 1, SR // 10):
                if j % HOP == 0:
                    continue
                sec = (begin + j) / SR
                dur, bins = coverage(lab, sec)
                new.append((i + off, j / HOP, begin + j))
                labels.append(bins)
                margins.append(
                    (dur > 0 and dur <= 0.20)
                    or (dur == 0 and any(a - 1.2 < sec < b + 0.2 for a, b in lab))
                )
        ix_parts.append(np.array(new))
        truth.append(np.stack(labels))
        g = groups[k + "shift"] = np.arange(start, start + len(new))
        groups[k + "edge"] = g[margins]
        start += len(new)
        off += len(a["paths"])
        counts[k] = [len(new), sum(margins)]
    dump(R / "offset_training.json", counts)
    return x, np.concatenate(ix_parts), np.concatenate(truth), lengths, groups


if __name__ == "__main__":
    torch.set_num_threads(3)
    for enc in sys.argv[1:]:
        v = (
            torch.tensor(np.array(feats(enc, "valid"))),
            metadata("valid"),
            refs("valid")[0],
        )
        d = extra_grid(data(enc, ["train", "room"]))
        fit(enc, "offset", d, v, seed=327, epochs=13, steps=130)
        del d
