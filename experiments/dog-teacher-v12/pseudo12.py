"""Selective pseudo-labels on Barkopedia's unlabeled, channel-disjoint recordings.
Only training-set teachers vote. No reference or pseudo-labeling on any validation
or test recording. Agreement with weak video tags is not assumed.
"""

import argparse
import time

import numpy as np
import torch
from apply11 import predict as historical
from cache11 import CACHE
from combine11 import primary
from fit12 import EXTENDED, RES, M, lab, matrix, test
from join12 import predict as join
from learning import catfit, display, save, stats

EXPERTS = (
    "tag_strong",
    "context_strong",
    "dense_strong_embed",
    "dense_strong_all",
    "seq_strong_all",
    "join12_strong",
    "b12_edge",
    "b12_skill",
)


def votes(device):
    p = "supplement"
    for k in EXPERTS:
        if k.startswith("b12_"):
            test(k, p)
        elif k == "join12_strong":
            join(p, k)
        else:
            historical(p, k, device, None)
        print(p, k, time.strftime("%T"), flush=True)
    return np.column_stack([primary(p, k) for k in EXPERTS])


def select(x):
    # Treat each architecture as one vote. A category cut near 0 is the
    # default log-odds midpoint. Borderline windows receive no pseudo-label.
    z = np.mean(x.clip(-6, 6), axis=1)
    yes = z >= 0
    q = np.mean((x >= 0) == yes[:, None], 1)
    trusted = (q >= 0.875) & (np.abs(z) > 1.6)
    confidence = np.clip((np.abs(z) - 0.6) / 2.8, 0.0, 1.0)
    return trusted, yes, confidence


def train(c, extra):
    k = c["name"]
    cols = c["cols"]
    xt = matrix("strong", cols)
    yt = lab("strong", "broad")
    w = np.ones(len(yt))
    if extra is not None:
        keep, pred, confidence = extra
        xa = matrix("supplement", cols)
        xt = np.vstack([xt, xa[keep]])
        yt = np.concatenate([yt, pred[keep]])
        w = np.r_[w, c["pseudo_scale"] * confidence[keep]]
    xv = matrix("valid", cols)
    yv = lab("valid", "broad")
    scores = []
    heads = []
    for seed, depth, it in [(1223, 5, 225), (1229, 6, 265), (1231, 7, 290)]:
        m = catfit(xt, yt, w, seed, depth, it, 0.065)
        name = k + "_" + str(seed) + ".cbm"
        m.save_model(str(M / name))
        heads.append(dict(file=name, seed=seed, depth=depth, iterations=it))
        scores.append(m.predict(xv, prediction_type="RawFormulaVal", thread_count=2))
        z = np.mean(scores, axis=0)
        display(k + " " + str(seed), stats(z, yv))
    np.save(CACHE / "valid" / (k + ".npy"), z)
    save(
        dict(cfg=c, heads=heads, metrics=dict(valid=stats(z, yv))), RES / (k + ".json")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    a = votes(args.device)
    keep, yes, conf = select(a)
    summary = dict(
        experts=EXPERTS,
        total=len(keep),
        accepted=int(keep.sum()),
        positive=int((yes & keep).sum()),
        negative=int((~yes & keep).sum()),
    )
    print(summary, flush=True)
    save(summary, RES / "pseudo_selection.json")
    for tag, scale in (("control", 0.0), ("dilute", 0.35), ("equal", 1.0)):
        cfg = dict(
            name="b12_" + tag,
            cols=EXTENDED + ["skill12"],
            parts=["strong"] + (["supplement"] if scale else []),
            pseudo_scale=scale,
        )
        train(cfg, (keep, yes, conf) if scale else None)
