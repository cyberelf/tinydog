"""Run the complete offline detector on a local audio recording."""

import argparse
from itertools import islice

import numpy as np
import torch
from audio4 import HOP, SR, chunks, signal
from decision import Decision
from evidence import SPECS, build, load_models
from sound import Legacy, transform
from specialist import Specialist


class Detector:
    def __init__(self, device="cpu"):
        self.choice = Decision()
        self.mode = self.choice.cfg["primary"]
        self.base = Legacy(device)
        self.special = {k: Specialist(k, device) for k in SPECS}
        self.models = load_models()

    @torch.inference_mode()
    def batch(self, x, lengths, ix, raw=False):
        embedded = {}
        base = self.base(x, lengths, embedded)
        gain = self.base(transform(x, "gain"), lengths)
        expert = {k: net(x, lengths)[k] for k, net in self.special.items()}
        inputs = build(base, gain, expert, embedded, ix, self.models)
        return inputs if raw else self.choice.predict(inputs)

    def scores(self, w, with_context=False):
        w = np.asarray(w, dtype="f")
        if w.ndim != 1 or not len(w) or not np.isfinite(w).all():
            raise ValueError("expected finite 16 kHz mono signal")
        stream = chunks(w)
        out = []
        while b := list(islice(stream, 8)):
            x = np.stack([a[0] for a in b])
            lengths = np.array([a[3] for a in b])
            ix = np.array(
                [
                    (i, s, (s + entry[1]) * HOP)
                    for i, entry in enumerate(b)
                    for s in entry[2]
                ]
            )
            out.append(self.batch(x, lengths, ix, raw=with_context))
        z = {k: np.concatenate([a[k] for a in out]) for k in out[0]}
        if with_context:
            from context import apply, cues, settings

            x = cues(z, np.zeros(len(z["v4"]), dtype=int))
            options = settings()
            z = self.choice.predict(z)
            for name in ("temporal", "tuned"):
                z[name] = apply(x, options[name]["weights"])
        assert all(
            len(a) == max(1, (len(w) - SR) // HOP + 1) and np.isfinite(a).all()
            for a in z.values()
        )
        return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument(
        "--mode",
        default="primary",
        choices=["primary", "expanded", "general", "temporal", "tuned"],
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    net = Detector(a.device)
    key = net.mode if a.mode == "primary" else a.mode
    use_context = key in ("temporal", "tuned")
    score = net.scores(signal(a.file), with_context=use_context)[key]
    if use_context:
        from context import settings

        c = {"threshold": settings()[key]["cut"]}
    else:
        c = net.choice.cfg[key]
    print("start_s,end_s,score,dog")
    for i, s in enumerate(score):
        t = i * HOP / SR
        print(f"{t:.1f},{t + 1:.1f},{s:.6f},{int(s >= c['threshold'])}")


if __name__ == "__main__":
    main()
