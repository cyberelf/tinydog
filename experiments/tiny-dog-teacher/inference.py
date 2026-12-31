"""Inference for the frozen one-second teacher or a separate contextual model."""

import argparse
import json

import numpy as np
import soundfile as sf
from conv import Teacher, aggregate, infer, predict
from data import ROOT, frontend, load
from head import Head, names, normalize, with_context
from scipy.signal import resample_poly


def get_model(key):
    if key == "conv720":
        net = Teacher()
    else:
        net = Head(context=(key == "beats2"))
    net.load_weights(str(ROOT / "models" / (key + ".safetensors")))
    net.eval()
    return net


def standardize(a, mirror=False):
    with np.load(
        ROOT / ("models/mirror.npz" if mirror else "models/standardize.npz")
    ) as d:
        return normalize(a, d["mean"], d["scale"])


def components(split):
    values = {"conv720": predict(get_model("conv720"), load(split, "mel"))}
    x = standardize(load(split, "beats"))
    values["beats1"] = infer(get_model("beats1"), x)
    values["beats2"] = infer(get_model("beats2"), with_context(x, names(split)))
    values["mirror"] = infer(
        get_model("mirror"), standardize(load(split, "mirror"), True)
    )
    return values


def combine(config, raw):
    return sum(aggregate(raw[key]) * w for key, w in config["weights"].items())


def chunks(a, stream=False):
    if not len(a):
        raise ValueError("empty waveform")
    if len(a) < 16000:
        a = np.pad(a, (0, 16000 - len(a)))
    if stream:
        t = [
            i + j
            for i in range(0, len(a) - 15871, 8000)
            for j in (0, 3840)
            if i + j + 15872 <= len(a)
        ]
        a = np.pad(a, (0, 128))
    else:
        t = list(range(0, len(a) - 15999, 8000))
    return np.array(t), np.stack([a[k : k + 16000] for k in t])


class Pipeline:
    def __init__(self, keys):
        self.nets = {k: get_model(k) for k in keys}
        if any(k.startswith("beats") for k in keys):
            from beats import Encoder

            self.be = Encoder()
        if "mirror" in keys:
            from beats import Encoder

            self.mirror = Encoder(mirror=True)

    def run(self, w, paths=None):
        out = {}
        if "conv720" in self.nets:
            m = self.nets["conv720"]
            out["conv720"] = np.concatenate(
                [predict(m, frontend(w[j : j + 96])) for j in range(0, len(w), 96)]
            )
        if hasattr(self, "be"):
            import mlx.core as mx
            from fbank import batch

            features = []
            for j in range(0, len(w), 64):
                f = batch(w[j : j + 64])[:, :96].numpy()
                features.append(np.asarray(self.be(mx.array(f))).astype("float16"))
            x = standardize(np.concatenate(features))
            if "beats1" in self.nets:
                out["beats1"] = infer(self.nets["beats1"], x)
            if "beats2" in self.nets:
                if paths is None:
                    paths = np.zeros(len(x))
                out["beats2"] = infer(self.nets["beats2"], with_context(x, paths))
        if hasattr(self, "mirror"):
            import mlx.core as mx
            from beats import mirror_fbank

            features = []
            for j in range(0, len(w), 64):
                f = mirror_fbank(w[j : j + 64])
                features.append(np.asarray(self.mirror(mx.array(f))).astype("float16"))
            x = standardize(np.concatenate(features), True)
            out["mirror"] = infer(self.nets["mirror"], x)
        return out


def read_audio(f):
    x, s = sf.read(f, dtype="float32", always_2d=True)
    x = x.mean(1)
    if s != 16000:
        x = resample_poly(x, 16000, s)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument(
        "--mode", choices=["single", "context", "alert", "cnn"], default="single"
    )
    p.add_argument(
        "--operating-point",
        choices=["balance", "recall90"],
        default="balance",
        help="validation operating point for one-second windows",
    )
    args = p.parse_args()
    if args.mode == "alert" and args.operating_point != "balance":
        p.error("The alert uses its own fixed threshold.")
    cfg = json.loads((ROOT / "lock.json").read_text())
    is_alert = args.mode == "alert"
    config = cfg["single" if is_alert else args.mode]
    t, w = chunks(read_audio(args.wav), is_alert)
    model = Pipeline(config["weights"])
    scores = combine(config, model.run(w))
    if is_alert:
        op = cfg["alert"]
        n = op["n"]
        cut = op["threshold"]
    else:
        n = 1
        cut = config[
            "recall_cut" if args.operating_point == "recall90" else "threshold"
        ]
    hits = 0
    triggered = False
    for k, score in zip(t, scores, strict=True):
        hits = hits + 1 if score >= cut else 0
        triggered |= hits >= n
        print(f"{k / 16000:.3f}s score={float(score):.5f} decision={int(hits >= n)}")
    if is_alert:
        print("alert", int(triggered))


if __name__ == "__main__":
    main()
