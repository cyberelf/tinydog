"""Run from the data directory with a V6 checkout in PYTHONPATH."""

import argparse
import csv
import numpy as np
from audio4 import signal, sig, digest
from prep import rows, home
from semantic import Semantic, windowed


def records(part):
    if part in ("room", "cal", "fresh"):
        wanted = {
            r["path"]: r["sha256"] for r in rows("partitions.csv") if r["split"] == part
        }
        for path, w in home("fresh" if part == "fresh" else "real"):
            if path in wanted:
                assert sig(w) == wanted.pop(path)
                yield path, w
        assert not wanted
    else:
        for r in rows("sources.csv"):
            name = r["path"]
            if name.startswith(part + "_audios/"):
                assert digest(name) == r["sha256"]
                yield name, signal(name)


def extract(net, part):
    scores = []
    labels = []
    emb = []
    buf = []
    stats = []

    def run():
        p, e = net.infer(np.concatenate(buf))
        scores.append(p)
        emb.append(e)
        buf.clear()

    for path, w in records(part):
        a = windowed(w)
        rms = (a**2).mean(1, dtype="d") ** 0.5
        idx = np.flatnonzero(np.diff(np.r_[False, abs(w) < 1.0e-6, False])).reshape(
            -1, 2
        )
        stats.append(
            (
                path,
                len(w),
                np.max(abs(w)),
                np.mean(w),
                np.mean(abs(w) >= 0.9999),
                np.max(idx[:, 1] - idx[:, 0], initial=0),
                np.max(rms),
                np.min(rms),
            )
        )
        labels.extend([path] * len(a))
        buf.append(a)
        if sum(map(len, buf)) >= 128:
            run()
    if buf:
        run()
    np.savez(
        part + "_yam.npz",
        paths=labels,
        prob=np.concatenate(scores),
        emb=np.concatenate(emb),
    )
    with open(part + "_health.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            ["path", "samples", "peak", "dc", "clip", "zero", "max_rms", "min_rms"]
        )
        out.writerows(stats)
    print(part, len(stats), len(labels), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("parts", nargs="+")
    a = p.parse_args()
    net = Semantic("yamnet.h5", a.device)
    for part in a.parts:
        extract(net, part)
