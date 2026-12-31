"""Use the same waveform features with capped inference batches for long recordings."""

from pathlib import Path
import argparse
import numpy as np
import torch
from cache11 import CACHE, index, waves, network, yam
from tables11 import layout
from encode11 import compute_all
from apply11 import features


def encode(p, v8, device, assets):
    root = CACHE / p
    done = root / "yam.done"
    if not done.is_file():
        net = network("yam", v8, device)
        seq = []
        for i, (_, x) in enumerate(waves(p)):
            seq.append(yam(net, x))
            if i % 5 == 0:
                print("yam", i, flush=True)
        vals, vec = [np.concatenate(v) for v in zip(*seq, strict=True)]
        if len(vals) != len(layout(index(p)["files"])[0]) or not np.isfinite(vec).all():
            raise ValueError("wrong encoder alignment")
        np.save(root / "yam.npy", vals)
        np.save(root / "yam_emb.npy", vec.astype("f2"))
        done.write_text("complete\n")
        del net, seq, vals, vec
        if device == "mps":
            torch.mps.empty_cache()
    compute_all(p, v8, device, assets, True)
    features(p, ["basic", "compact", "additional"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    a = ap.parse_args()
    torch.set_num_threads(2)
    encode("play", a.v8, a.device, a.assets)
