"""Audio-only evidence. Frame, region and coarse scores use the same time base."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from audio4 import ROOT, loadjson
from front5 import Front
from head import load_head, predict
from model5 import LastBlock, dtype, restore
from prep import metadata, pcm

LEG = loadjson(ROOT / "legacy.json")


class Legacy:
    def __init__(self, device):
        self.dev = device
        self.nets = {k: Front(k, device) for k in ("atst", "passt")}
        self.base = {k: LastBlock(k, False).to(device).eval() for k in self.nets}
        self.v4 = {k: load_head(k) for k in LEG["v4"]["weights"]}
        self.v5 = {k: restore(k, device) for k in LEG["v5"]["weights"]}

    @torch.inference_mode()
    def __call__(self, wave, lengths, features=None):
        scores = {}
        ix = np.column_stack(
            [np.arange(len(wave)).repeat(19), np.tile(np.arange(19), len(wave))]
        )
        for k, net in self.nets.items():
            x = torch.from_numpy(net(wave)).to(device=self.dev, dtype=dtype(self.dev))
            top, tag = self.base[k](x[:, 250:])
            inp = torch.cat((top, tag), -1).half().cpu()
            if features is not None:
                features[k] = inp.numpy()
            scores["as_" + k] = tag.float().cpu().numpy()
            for name, m in self.v4.items():
                if name.startswith(k + "_"):
                    scores["4" + name] = predict(m, inp, ix, lengths).reshape(-1, 19)
            for name, m in self.v5.items():
                if name.startswith(k + "_"):
                    s, d, l = m(x)
                    scores["5" + name] = s.cpu().numpy()
                    scores["frame" + name] = d.cpu().numpy()
                    scores["local" + name] = l.cpu().numpy()
        for v in ("4", "5"):
            c = LEG["v" + v]
            scores["v" + v] = (
                sum(scores[v + k] * p for k, p in c["weights"].items()) - c["threshold"]
            )
        return scores


def store_arrays(net, tag, part, batch, view="raw"):
    out = Path(tag + "_" + view + "_" + part + ".npz")
    if out.exists():
        return
    x = np.asarray(pcm(part)).copy()
    l = metadata(part)["lengths"]
    a = []
    print("start", out, len(x), time.strftime("%T"), flush=True)
    for i in range(0, len(x), batch):
        w = np.array(x[i : i + batch])
        rows = net(transform(w, view), l[i : i + batch])
        a.append(rows)
        if i % (batch * 20) == 0:
            print(out, i, time.strftime("%T"), flush=True)
    arrays = {k: np.concatenate([b[k] for b in a]) for k in a[0]}
    for k, y in arrays.items():
        if not np.isfinite(y).all():
            raise ArithmeticError(k)
    partial = out.with_suffix(".tmp")
    with partial.open("wb") as h:
        np.savez(h, **arrays)
    partial.replace(out)
    print("done", out, time.strftime("%T"), flush=True)


def transform(w, view):
    if view == "raw":
        return w
    if view == "gain":
        rms = np.sqrt(np.mean(w * w, axis=1, keepdims=True) + 1.0e-10)
        return w * np.minimum(
            0.10 / rms, 0.975 / np.maximum(abs(w).max(1, keepdims=True), 1.0e-6)
        ).clip(0, 25)
    if view.startswith("pitch"):
        # Pitch and duration changes with a known inverse mapping, no input removed by slowing down.
        from scipy.signal import resample_poly

        m = int(view[5:])
        v = resample_poly(w, 100, m, axis=1)
        return np.pad(v, ((0, 0), (0, w.shape[1] - v.shape[1])))
    raise ValueError(view)


def run():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["legacy", "atst", "passt", "beats"])
    p.add_argument("parts", nargs="+")
    p.add_argument("--view", default="raw")
    p.add_argument("--device", default="mps")
    p.add_argument("--bs", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.name == "legacy":
        net = Legacy(a.device)
    else:
        from specialist import Specialist

        net = Specialist(a.name, a.device)
    for k in a.parts:
        store_arrays(net, a.name, k, a.bs, a.view)


if __name__ == "__main__":
    run()
