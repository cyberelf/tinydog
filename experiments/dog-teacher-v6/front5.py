"""Cache the frozen first eleven blocks and an intermediate tap, without labels."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from backbone import Encoder, spectrum, tokens, transformer
from prep import pcm

ENCODERS = ("atst", "passt")


class Front(Encoder):
    @torch.inference_mode()
    def __call__(self, wave):
        x = spectrum(wave, self.key).to(device=self.device, dtype=self.dtype)
        x = tokens(x, self.key, self.w)
        z = transformer(x, self.w, self.key, early=True)
        z = z.cpu().numpy().astype("float16", copy=False)
        if not np.isfinite(z).all():
            raise ValueError("non-finite features")
        return z


def path(k, part):
    return Path(k + "_" + part + ".npy")


def extract(net, part):
    f = path(net.key, part)
    x = pcm(part)
    if f.exists():
        assert len(np.load(f, mmap_mode="r")) == len(x)
        return
    print("begin", f, len(x), time.strftime("%T"), flush=True)
    tmp = f.with_suffix(".part")
    x = np.array(x)
    out = None
    for i in range(0, len(x), 16):
        z = net(np.array(x[i : i + 16]))
        if out is None:
            out = np.empty((len(x), *z.shape[1:]), dtype=np.float16)
        out[i : i + 16] = z
        if i % 480 == 0:
            print(f, i, len(x), time.strftime("%T"), flush=True)
    del x
    with tmp.open("wb") as handle:
        np.save(handle, out)
    del out
    tmp.replace(f)
    print("done", f, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--encoders", nargs="+", default=ENCODERS)
    a = p.parse_args()
    torch.set_num_threads(4)
    for k in a.encoders:
        net = Front(k, a.device)
        for part in a.parts:
            extract(net, part)
