"""A training-independent mobile SED encoder. Output scores every 40 ms."""

from pathlib import Path
import argparse
import json
import time
import numpy as np
import onnxruntime as rt
from scipy.special import logit
from assets18 import NET, verify
from cache11 import CACHE, index
from soundtags import TAGS


class Model:
    def __init__(self, path, threads=1):
        verify(path)
        tags = json.loads((path / "labels.json").read_text())
        if len(set(tags)) != 447:
            raise ValueError("bad labels")
        self.labels = np.array(
            [tags.index(k) for k in TAGS + ["Breathing", "Wail, moan"]]
        )
        op = rt.SessionOptions()
        op.intra_op_num_threads = threads
        op.inter_op_num_threads = 1
        op.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = rt.InferenceSession(
            str(path / NET), sess_options=op, providers=["CPUExecutionProvider"]
        )
        if [
            (x.name, x.shape) for x in self.net.get_inputs() + self.net.get_outputs()
        ] != [("waveform", [1, 160000]), ("scores", [1, 250, 447])]:
            raise ValueError("wrong inference contract")

    def __call__(self, x):
        z = self.net.run(["scores"], {"waveform": x[None, :].astype("f", copy=False)})[
            0
        ][0][:, self.labels]
        if not (z.min() >= 0 and z.max() <= 1):
            raise ValueError("bad probabilities")
        return logit(z.clip(1e-7, 1.0 - 1e-7))


def compute(model, p):
    m = index(p)
    folder = CACHE / p
    out = folder / "eff18.npy"
    shape = (m["files"][-1][3], len(model.labels))
    if out.is_file():
        if np.load(out, mmap_mode="r").shape != shape:
            raise ValueError("bad cache")
        return
    tmp = out.with_suffix(".part.npy")
    if not tmp.exists():
        data = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype="f2")
        data[:] = np.nan
    data = np.load(tmp, mmap_mode="r+")
    if data.shape != shape:
        raise ValueError("wrong work shape")
    audio = np.memmap(folder / "pcm.bin", mode="r", dtype="f").reshape(-1, 160000)
    if len(audio) != len(m["chunks"]):
        raise ValueError("missing audio")
    t = time.time()
    for i, (x, (a, b, l, r)) in enumerate(zip(audio, m["chunks"], strict=True)):
        if np.isfinite(data[a:b]).all():
            continue
        if not 0 <= l < r <= 250 or r - l != b - a:
            raise ValueError("misaligned block")
        data[a:b] = model(x)[l:r]
        if i in (0, 9) or i % 250 == 249:
            print(
                p,
                i + 1,
                len(audio),
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
            data.flush()
    data.flush()
    if not np.isfinite(data).all():
        raise ValueError("missing frames")
    tmp.replace(out)
    print(p, shape, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--assets", type=Path, default=Path("models/eff18"))
    a = ap.parse_args()
    model = Model(a.assets, a.threads)
    for p in a.parts:
        compute(model, p)
