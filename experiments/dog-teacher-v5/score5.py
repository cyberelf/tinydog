"""Seal predictions before loading the retest labels. No calibration or selection here."""

import argparse
import time
from datetime import UTC, datetime

import numpy as np
import torch
from audio4 import ROOT, R, digest, dump, loadjson
from choose5 import NAMES
from inference import Network, configuration
from prep import metadata, pcm


def old(part):
    info = loadjson(R / "prior.json")
    f = R / ("prior_" + part + ".npz")
    assert digest(f) == info["scores"][part]
    with np.load(f) as d:
        return dict(d)


def compute(net, part):
    wave = pcm(part)
    d = metadata(part)
    rows, slots, offsets = d["ix"].T
    paths = d["paths"][rows]
    prior = old(part)
    np.testing.assert_array_equal(prior["paths"], paths)
    np.testing.assert_array_equal(prior["offsets"], offsets)
    result = {k: np.full(len(rows), np.nan, dtype="f") for k in NAMES}
    for i in range(0, len(wave), 16):
        x = np.array(wave[i : i + 16])
        values = net.raw(x)
        assert values.keys() == result.keys()
        mask = (rows >= i) & (rows < i + len(x))
        for k, z in values.items():
            result[k][mask] = z[rows[mask] - i, slots[mask]]
        if not i % 192 or i + len(x) == len(wave):
            print(part, i + len(x), len(wave), time.strftime("%T"), flush=True)
    assert all(np.isfinite(z).all() for z in result.values())
    return {**result, "paths": paths, "groups": d["group"][rows], "offsets": offsets}


def main(device):
    torch.set_num_threads(4)
    cfg = configuration(True)
    net = Network(NAMES, device)
    log = {"selection": digest(ROOT / "selection.json"), "device": device, "scores": {}}
    for part in ("valid", "test", "fresh"):
        dest = R / (part + "_scores.npz")
        scores = compute(net, part)
        if part == "valid":
            with np.load(dest) as raw:
                log["reloaded_validation_max_abs"] = {
                    k: float(np.abs(raw[k] - scores[k]).max()) for k in NAMES
                }
                for k in NAMES:
                    np.testing.assert_allclose(scores[k], raw[k], atol=0.03, rtol=0.001)
        else:
            with dest.open("xb") as f:
                np.savez_compressed(f, **scores)
        log["scores"][part] = digest(dest)
    log["sealed_utc"] = datetime.now(UTC).isoformat()
    assert cfg["frozen_utc"] <= log["sealed_utc"]
    dump(R / "predictions.json", log, True)
    print("sealed", log["sealed_utc"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    main(p.parse_args().device)
