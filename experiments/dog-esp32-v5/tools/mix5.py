"""Use an estimate of acoustic domain to learn a correction to the main logit."""

import json

import mlx.core as mx
import numpy as np
from context import history, score
from score_ba import best_cut
from train5 import DEV, Context, T, data


def measure(name):
    cfg = json.loads((T / (name + ".json")).read_text())
    if not cfg["domain"]:
        return
    pred = []
    for p in DEV:
        xx, ids, y = data(p, cfg["source"])
        m = history(ids, cfg["past"])
        net = Context(xx.shape[-1], cfg["past"], cfg["width"])
        net.load_weights(str(T / (name + ".npz")))
        net.eval()
        x = mx.array(xx)
        out = np.concatenate(
            [
                np.asarray(
                    net((x[mx.array(m[j : j + 256])].astype(mx.float32) + 128) / 24)
                )
                for j in range(0, len(m), 256)
            ]
        )
        z = np.asarray(score(mx.array(out[:, :7])))
        pred.append((z, out[:, 7], y[:, 0].astype(bool)))
    hypotheses = []
    for mult in np.arange(-8, 17) / 16:
        pairs = [((z + mult * u).astype("f"), y) for z, u, y in pred]
        cut, val = best_cut(pairs)
        ba = [((z[y] >= cut).mean() + (z[~y] < cut).mean()) / 2 for z, y in pairs]
        hypotheses.append((val, mult, cut, ba))
    v, m, cut, b = max(hypotheses)
    d = [(u > 0).mean() for _, u, _ in pred]
    print(name, round(v * 100, 3), m, *[round(100 * x, 2) for x in b + d], flush=True)
    (T / (name + "_domain.json")).write_text(json.dumps(hypotheses))


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        measure(name)
