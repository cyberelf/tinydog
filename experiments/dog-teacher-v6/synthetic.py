"""Supplementary controlled check. Select by filename hash, before decoding references."""

import csv
import hashlib
import io
import tarfile
import time
from collections import defaultdict

import numpy as np
import torch
from audio4 import HOP, SR, R, digest
from inference import Detector
from newdata import FILES, dst
from prep import coverage, home


def chosen():
    return sorted(
        [f"{n}.wav" for n in range(2500)],
        key=lambda name: hashlib.sha256(("control-166-" + name).encode()).hexdigest(),
    )[:768]


def extract():
    assert digest(dst("synth")) == FILES["synth"][2]
    wanted = set(chosen())
    torch.set_num_threads(4)
    net = Detector(__import__("os").environ.get("DEVICE", "mps"))
    names = []
    features = []
    block = []

    def run(batch):
        w = np.stack(batch)
        lengths = np.repeat(w.shape[1], len(batch))
        ix = np.array([(j, t, t * HOP) for j in range(len(batch)) for t in range(19)])
        features.append(net.batch(w, lengths, ix, raw=True))

    for name, x in home("synth"):
        if name not in wanted:
            continue
        wanted.remove(name)
        names.append(name)
        assert len(x) == 10 * SR
        block.append(x)
        if len(block) == 8:
            run(block)
            block = []
            if len(names) % 80 == 0:
                print(len(names), time.strftime("%T"), flush=True)
    assert not wanted and not block
    np.savez_compressed(
        R / "control_evidence.npz",
        **{k: np.concatenate([f[k] for f in features]) for k in features[0]},
        paths=np.repeat(names, 19),
    )
    print("control features", len(names), time.strftime("%T"), flush=True)


def reference(names):
    assert (R / "second_predictions.json").exists()
    assert set(names) == set(chosen())
    wanted = set(names)
    labels = defaultdict(list)
    with tarfile.open("meta.tar.gz") as tar:
        p = next(
            n
            for n in tar.getnames()
            if n.endswith("synthetic21_validation/soundscapes.tsv")
        )
        reader = csv.DictReader(
            io.StringIO(tar.extractfile(p).read().decode("utf-8-sig")), delimiter="\t"
        )
        for v in reader:
            if v["filename"] in wanted and v["event_label"] == "Dog":
                labels[v["filename"]].append((float(v["onset"]), float(v["offset"])))
    return np.array(
        [coverage(labels[name], (n % 19) * 0.5)[0] > 0 for n, name in enumerate(names)]
    )


if __name__ == "__main__":
    extract()
