"""Compute and seal model scores before joining the evaluation annotations."""

import argparse
import time
from datetime import UTC, datetime

import numpy as np
import torch
from audio4 import ROOT, R, digest, dump, loadjson
from backbone import Encoder
from choose4 import ENC, NAMES, OLD, frozen
from head import load_head, predict
from prep import metadata, pcm


def lock():
    cfg = loadjson(ROOT / "selection.json")
    assert cfg["protocol"] == digest(ROOT / "protocol.json")
    for p, h in cfg["files"].items():
        assert digest(ROOT / p) == h, p
    return cfg


def heads(keys):
    return {k: load_head(k) for k in keys if k not in OLD}


def apply(models, features, ix, lengths):
    out = {}
    for k, m in models.items():
        enc = k.split("_")[0]
        if enc not in features:
            assert enc == "joint"
            features["joint"] = torch.cat([features[v] for v in ENC], -1)
        out[k] = predict(m, features[enc], ix, lengths)
    return out


def score(part, models, encoders):
    x = pcm(part)
    d = metadata(part)
    scores = frozen(part)
    scores.update({k: np.empty(len(d["ix"]), dtype="f") for k in models})
    for i in range(0, len(x), 64):
        end = min(i + 64, len(x))
        sel = (d["ix"][:, 0] >= i) & (d["ix"][:, 0] < end)
        ix = d["ix"][sel].copy()
        ix[:, 0] -= i
        a = np.array(x[i:end])
        arrays = {}
        for k, net in encoders.items():
            z = np.concatenate([net(a[j : j + 16]) for j in range(0, len(a), 16)])
            arrays[k] = torch.from_numpy(z)
        pred = apply(models, arrays, ix, d["lengths"][i:end])
        for k, z in pred.items():
            scores[k][sel] = z
        if i % 256 == 0 or end == len(x):
            print(part, end, len(x), time.strftime("%T"), flush=True)
    assert all(np.isfinite(z).all() and len(z) == len(d["ix"]) for z in scores.values())
    scores["paths"] = d["paths"][d["ix"][:, 0]]
    scores["offsets"] = d["ix"][:, 2]
    scores["groups"] = d["group"][d["ix"][:, 0]]
    return scores


def main(device):
    torch.set_num_threads(4)
    cfg = lock()
    log = {"selection": digest(ROOT / "selection.json"), "device": device, "scores": {}}
    encoders = {k: Encoder(k, device) for k in ENC}
    models = heads(NAMES)
    for part in ("test", "fresh"):
        path = R / (part + "_scores.npz")
        if not path.exists():
            s = score(part, models, encoders)
            with path.open("xb") as f:
                np.savez_compressed(f, **s)
        log["scores"][part] = digest(path)
    log["scores"]["valid"] = digest(R / "valid_scores.npz")
    log["sealed_utc"] = datetime.now(UTC).isoformat()
    assert log["sealed_utc"] >= cfg["frozen_utc"]
    dump(R / "predictions.json", log, True)
    print("sealed", log["sealed_utc"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    main(p.parse_args().device)
