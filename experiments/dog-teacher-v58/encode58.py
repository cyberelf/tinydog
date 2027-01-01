"""Encode original 10 s blocks with no interaction across recordings."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from learning import save
from model58 import (
    MODELS,
    PHRASES,
    RES,
    SHA,
    Heads,
    Metal,
    mel,
    reference,
    text,
    weights,
)

SIZES = {
    "cell": (64, len(PHRASES)),
    "scene": (len(PHRASES),),
    "local": (64, 1024),
    "raw": (64, 768),
    "global_audio": (1024,),
}
SIZE = sum(int(np.prod(u)) for u in SIZES.values())


class Sound:
    def __init__(self, folder, device):
        w = weights(folder)
        f = MODELS / "prompts58.pt"
        if not f.is_file():
            v = text(w, folder)
            torch.save({"vectors": v, "words": PHRASES, "source": SHA}, f)
        data = torch.load(f, map_location="cpu", weights_only=True)
        if data["words"] != PHRASES or data["source"] != SHA:
            raise ValueError("prompts")
        self.head = Heads(w, data["vectors"])
        self.encoder = (
            Metal(w, device == "half") if device != "cpu" else lambda m: reference(m, w)
        )

    @torch.inference_mode()
    def encode(self, wave):
        out = self.head(self.encoder(mel(wave)))
        a = torch.cat([out[k].reshape(len(wave), -1) for k in SIZES], 1).half().numpy()
        if a.shape != (len(wave), SIZE) or not np.isfinite(a).all():
            raise ValueError("bad features")
        return a


@torch.inference_mode()
def proof(folder, net):
    w = weights(folder)
    rng = np.random.default_rng(5811)
    x = rng.normal(0, 0.001, (2, 160000)).astype("f")
    x[0, 72000:75400] += 0.24 * np.sin(0.17 * np.arange(3400))
    x[1, 50100:63500] += 0.02 * rng.standard_normal(13400)
    t = mel(x)
    ref = reference(t, w)
    h = net.head(ref)
    a = reference(t[:1], w)
    torch.testing.assert_close(a, ref[:1], rtol=3e-4, atol=2e-4)
    out = {}
    for half in [False, True]:
        y = Metal(w, half)(t)
        r = net.head(y)
        item = {
            "relative": float((ref - y).norm() / ref.norm()),
            "frame_max_delta": float((r["cell"] - h["cell"]).abs().max()),
            "scene_max_delta": float((r["scene"] - h["scene"]).abs().max()),
        }
        print("check", half, item, flush=True)
        if item["relative"] > (0.02 if half else 0.0001):
            raise ValueError("reference")
        out["fp16" if half else "fp32"] = item
    save(out, RES / "proof58.json")


def read(p):
    n = len(index(p)["chunks"])
    path = CACHE / p / "fine58.bin"
    if path.stat().st_size != n * SIZE * 2:
        raise ValueError("incomplete")
    data = np.memmap(path, mode="r", dtype="f2", shape=(n, SIZE))
    out = {}
    s = 0
    for k, sh in SIZES.items():
        t = s + int(np.prod(sh))
        out[k] = data[:, s:t].reshape(n, *sh)
        s = t
    return out


def process(net, p, batch):
    n = len(index(p)["chunks"])
    path = CACHE / p / "fine58.bin"
    if path.is_file():
        read(p)
        return
    x = np.memmap(CACHE / p / "pcm.bin", mode="c", dtype="f").reshape(-1, 160000)
    if len(x) != n:
        raise ValueError("block count")
    tmp = path.with_suffix(".partial")
    start = time.time()
    with tmp.open("wb") as f:
        for i in range(0, n, batch):
            y = net.encode(x[i : i + batch])
            y.tofile(f)
            if i % (100 * batch) == 0 or i + batch >= n:
                print(
                    p,
                    min(n, i + batch),
                    n,
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    tmp.rename(path)
    read(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", choices=("cpu", "half", "full"), default="half")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Sound(args.assets, args.device)
    if args.check:
        proof(args.assets, net)
    for part in args.parts:
        process(net, part, args.batch)
