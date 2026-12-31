"""Offline detector. Returns one score and decision for every 1 s window at stride 0.5 s."""

import argparse
from itertools import islice

import numpy as np
import torch
from audio4 import HOP, ROOT, SR, chunks, digest, loadjson, signal
from front5 import Front
from joint5 import load_joint, pack
from model5 import dtype, restore


def configuration(all_files=False):
    c = loadjson(ROOT / "selection.json")
    for p, h in c["files"].items():
        if (all_files or p.startswith(("encoder/", "models/"))) and digest(
            ROOT / p
        ) != h:
            raise RuntimeError("File failed verification: " + p)
    return c


class Network:
    def __init__(self, names, device):
        self.device = device
        self.joint = load_joint() if "joint" in names else None
        encoders = (
            ["atst", "passt"]
            if self.joint is not None
            else sorted({n.split("_")[0] for n in names})
        )
        self.encoders = {k: Front(k, device) for k in encoders}
        self.models = {n: restore(n, device) for n in names if n != "joint"}

    @torch.inference_mode()
    def raw(self, wave):
        result = {}
        arrays = {}
        for key, net in self.encoders.items():
            arrays[key] = net(wave)
            x = torch.from_numpy(arrays[key]).to(self.device, dtype=dtype(self.device))
            for name, m in self.models.items():
                if m.enc == key:
                    result[name] = m(x)[0].cpu().numpy()
        if self.joint is not None:
            joint = pack(arrays["atst"], arrays["passt"], wave)
            result["joint"] = self.joint(joint)[0].numpy()
        return result


class Detector:
    def __init__(self, mode="primary", device="cpu", operating="balanced"):
        cfg = configuration()
        self.config = (
            cfg["primary"]
            if mode == "primary"
            else {**cfg["singles"], **cfg["controls"]}[mode]
        )
        if operating == "balanced":
            self.threshold = self.config["threshold"]
        elif mode == "primary" and operating in self.config["extra"]:
            self.threshold = self.config["extra"][operating]["threshold"]
        else:
            raise ValueError("Use a supported operating point of the primary model.")
        self.net = Network(self.config["weights"], device)

    def scores(self, w):
        w = np.asarray(w, dtype=np.float32)
        if w.ndim != 1 or not len(w) or not np.isfinite(w).all():
            raise ValueError("finite nonempty 16 kHz mono input required")
        stream = chunks(w)
        output = []
        while batch := list(islice(stream, 16)):
            raw = self.net.raw(np.stack([a[0] for a in batch]))
            scores = sum(raw[k] * v for k, v in self.config["weights"].items())
            output.extend(scores[i, a[2]] for i, a in enumerate(batch))
        merged = np.concatenate(output)
        if (
            len(merged) != max(1, 1 + (len(w) - SR) // HOP)
            or not np.isfinite(merged).all()
        ):
            raise RuntimeError("Unexpected score output")
        return merged

    def detect(self, w):
        for j, z in enumerate(self.scores(w)):
            yield j * HOP / SR, float(z), int(float(z) >= self.threshold)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument(
        "--mode",
        choices=(
            "primary",
            "tuned_mix",
            "joint",
            "fixed",
            "plain",
            "tune",
            "home",
            "clean",
        ),
        default="primary",
    )
    p.add_argument(
        "--operating",
        choices=("balanced", "precision95", "recall95"),
        default="balanced",
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    model = Detector(a.mode, a.device, a.operating)
    print("start_s,score,dog")
    for t, z, y in model.detect(signal(a.audio)):
        print(f"{t:.2f},{z:.9g},{y}")
