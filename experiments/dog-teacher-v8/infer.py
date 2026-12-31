"""Run the V7–V9 research models on local audio. Input is never uploaded."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "eff/mn10.pt": "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e",
    "eff/mn40.pt": "09624dca1c53128255c65c5a52ff49ae91bb01fe17f0e13b3c3a0c9f24a8478b",
}


class Pipeline:
    def __init__(self, v6, root, device):
        sys.path.insert(0, str(Path(v6).resolve()))
        from inference import Detector
        from semantic import Semantic
        from mobile import MultiScale
        from frames8 import Tags
        from score import load

        self.root = Path(root)
        self.c, self.models = load(root)
        self.c8 = json.loads((self.root / "choice8.json").read_text())
        self.c9 = json.loads((self.root / "choice9.json").read_text())
        for filename, digest in {**SOURCES, **self.c8["models"]}.items():
            with (self.root / filename).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(filename)
        self.v6 = Detector(device)
        self.tags = [Tags(k, device) for k in ["atst", "passt"]]
        self.mobile = [MultiScale(self.root / f, device) for f in SOURCES]
        self.yam = Semantic(self.root / "yamnet.h5", device)
        self.probe = np.load(self.root / "probe.npy")

    def detect(self, w):
        from audio4 import chunks
        from semantic import windowed
        from branch import cat_guard, rescue, features
        from score import predict
        from domain8 import make_features
        from refine8 import predict8, logits
        import precision9
        from itertools import islice

        rows = windowed(w)
        n = np.zeros(len(rows), dtype=int)
        semantic = [self.yam.infer(rows[i : i + 100]) for i in range(0, len(rows), 100)]
        p, emb = [np.concatenate(col) for col in zip(*semantic)]
        h = emb @ self.probe[:-1] + self.probe[-1]
        stream = chunks(w)
        bag = {}
        tagged = [[], [], [], []]
        while block := list(islice(stream, 6)):
            pcm = np.stack([e[0] for e in block])
            lengths = np.array([e[3] for e in block])
            ix = np.array(
                [(i, s, (s + e[1]) * 8000) for i, e in enumerate(block) for s in e[2]]
            )
            inp = self.v6.batch(pcm, lengths, ix, raw=True)
            for k, v in inp.items():
                bag.setdefault(k, []).append(v)
            for dst, net in zip(tagged, self.tags + self.mobile, strict=True):
                dst.append(net.aligned(pcm)[ix[:, 0], ix[:, 1]])
        m, q = features(
            {k: np.concatenate(v).astype("d") for k, v in bag.items()}, p, n, h
        )
        r = rescue(p, n)
        guard = cat_guard(p, n)
        out = predict(self.c, self.models, m, q, r, guard)
        a, b, c, d = [np.concatenate(t) for t in tagged]
        x = make_features(n, a, b, c, d, p)
        out = predict8(self.c, self.c8, out, x, r, guard, self.root)
        evidence = precision9.evidence(
            n,
            q + 0.06,
            logits("wide8", x, self.root),
            out["wide8"],
            (c + d) / 2,
            a,
            b,
            p,
        )
        out.update(precision9.run(self.c9, *evidence, root=self.root))
        if not all(len(z) == len(n) and np.isfinite(z).all() for z in out.values()):
            raise ValueError("bad output")
        return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("audio", nargs="+", type=Path)
    a.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    a.add_argument("--v6", default=ROOT.parent / "dog-teacher-v6", type=Path)
    a.add_argument("--models", default=ROOT, type=Path)
    a.add_argument(
        "--mode",
        default="joint9",
        choices=[
            "joint9",
            "precision9",
            "fscore9",
            "wide8",
            "hybrid8",
            "vocal8",
            "v6",
            "home",
            "recall",
            "guarded",
        ],
    )
    opt = a.parse_args()
    if not (opt.models / "yamnet.h5").is_file():
        a.error(
            "Model bundle missing. Read the reproduction instructions before running inference."
        )
    runner = Pipeline(opt.v6, opt.models, opt.device)
    from audio4 import signal
    import csv

    output = csv.writer(sys.stdout)
    output.writerow(["file", "start_s", "end_s", "mode", "margin", "dog"])
    for path in opt.audio:
        scores = runner.detect(signal(path))[opt.mode]
        for i, v in enumerate(scores):
            output.writerow(
                [path.name, i * 0.5, i * 0.5 + 1, opt.mode, round(v, 6), int(v >= 0)]
            )


if __name__ == "__main__":
    main()
