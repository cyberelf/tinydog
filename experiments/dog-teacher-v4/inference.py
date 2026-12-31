"""Predict dog vocalization presence in each window of an arbitrary audio recording."""

import argparse
from itertools import islice

import numpy as np
import torch
from audio4 import SR, chunks, signal
from backbone import Encoder
from choose4 import ENC, OLD, combine
from score4 import apply, heads, lock


class Detector:
    def __init__(self, mode="primary", device="cpu", operating="balanced"):
        cfg = lock()
        self.mode = cfg["primary"] if mode == "primary" else mode
        self.config = cfg[self.mode]
        self.threshold = (
            self.config["threshold"]
            if operating == "balanced"
            else self.config["extra"][operating]["threshold"]
        )
        keys = self.config["weights"]
        self.models = heads(keys)
        used = {k.split("_")[0] for k in self.models}
        self.encoders = {
            k: Encoder(k, device) for k in ENC if k in used or "joint" in used
        }
        self.prior = None
        if set(keys).intersection(OLD):
            from prior4 import Prior

            self.prior = Prior(device)

    @torch.inference_mode()
    def scores(self, w):
        w = np.asarray(w, dtype="f")
        if w.ndim != 1 or not len(w) or not np.isfinite(w).all():
            raise ValueError("finite mono audio required")
        stream = chunks(w)
        out = []
        while batch := list(islice(stream, 16)):
            x = np.stack([v[0] for v in batch])
            lengths = np.array([v[3] for v in batch])
            ix = np.array(
                [
                    (i, t, (t + item[1]) * 8000)
                    for i, item in enumerate(batch)
                    for t in item[2]
                ]
            )
            features = {k: torch.from_numpy(v(x)) for k, v in self.encoders.items()}
            out.append(apply(self.models, features, ix, lengths))
        raw = {k: np.concatenate([v[k] for v in out]) for k in self.models}
        if self.prior is not None:
            raw.update(self.prior.score(w))
        merged = combine(self.config, raw)
        assert (
            len(merged) == max(1, (len(w) - SR) // 8000 + 1)
            and np.isfinite(merged).all()
        )
        return merged

    def detect(self, w):
        for i, score in enumerate(self.scores(w)):
            yield i * 0.5, float(score), int(float(score) >= self.threshold)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument(
        "--mode", choices=["standard", "fusion", "primary"], default="primary"
    )
    p.add_argument(
        "--operating",
        choices=["balanced", "precision95", "recall95"],
        default="balanced",
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    model = Detector(a.mode, a.device, a.operating)
    print("start_s,score,dog")
    for t, z, y in model.detect(signal(a.audio)):
        print(f"{t:.2f},{z:.7f},{y}")
