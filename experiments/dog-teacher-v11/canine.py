"""Local, weights-only adapters for additional dog-specific feature extractors.

Canine phonetic models (Wang et al., ACL 2025). No labels or source IDs here.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import interp
from frames import BLOCK, CACHE, HOP
from specialist import (
    Specialist,
    beats,
    beats_mel,
    cnn_input,
    dense,
    relative_bias,
    subset,
)
from torch import nn
from torch.nn import functional as F

DOG_HASH = "24c7e51d7f5628dbe59cac40f28975d824be9ec31c719684d0db5e164e331528"
HUBERT_HASH = "93ae6c752c3f79dfb22025720b01c3a222b36dc066940b47d17203d913c7f431"


def read_ckpt(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(path)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def beats_pack(w, device, dtype):
    w = dict(w)
    base = "encoder.pos_conv.0."
    if base + "weight_v" in w:
        a, b = (w[base + k].float() for k in ["weight_g", "weight_v"])
    else:
        a, b = (
            w[base + "parametrizations.weight.original" + str(i)].float()
            for i in (0, 1)
        )
    w["pos"] = b * a / b.norm(dim=(0, 1), keepdim=True)
    bias = relative_bias(w)
    return {k: v.to(device, dtype) for k, v in w.items()}, bias.to(device, dtype)


class DogSED:
    def __init__(self, folder, device):
        self.device = device
        self.dt = torch.float32 if device == "cpu" else torch.float16
        raw = read_ckpt(Path(folder) / "beats_sed_dog.ckpt", DOG_HASH)
        state = raw["sed_student"]
        self.enc, self.bias = beats_pack(
            subset(state, "BEATs_model.encoder."), device, self.dt
        )
        layers = sum(
            k.startswith("rnn.rnn.weight_ih_l") and not k.endswith("_reverse")
            for k in state
        )
        self.rnn = nn.GRU(
            256, 256, num_layers=layers, batch_first=True, bidirectional=True
        )
        self.rnn.load_state_dict(subset(state, "rnn.rnn."))
        self.rnn.eval()
        self.w = {
            k: v.to(device, self.dt)
            for k, v in state.items()
            if k.startswith(("cnn.", "cat_tf."))
        }
        self.head = {k: v.float() for k, v in state.items() if k.startswith("dense.")}

    @torch.inference_mode()
    def forward(self, wave, both=False):
        z = beats(beats_mel(wave).to(self.device, self.dt), self.enc, self.bias)
        y = (
            F.adaptive_avg_pool1d(z.float().cpu().transpose(1, 2), 156)
            .transpose(1, 2)
            .to(self.device, self.dt)
        )
        # ATST-SED instance min-max [0,1]. V6's CP experts instead use [-1,1].
        m = cnn_input(wave)
        out = []
        for inp in [(m + 1) * 0.5] + ([m] if both else []):
            c = Specialist.conv(self, inp.to(self.device, self.dt))
            u = dense(torch.cat([c, y], -1), self.w, "cat_tf")
            h, _ = self.rnn(u.float().cpu())
            out.append(dense(h, self.head, "dense"))
        return interp(torch.cat(out, 2))

    def __call__(self, w):
        return self.forward(w)


def save_tracks(net, src, part, batch):
    base = CACHE / part
    out = base / (src + ".bin")
    if out.exists():
        return
    t = time.time()
    m = json.loads((base / "manifest.json").read_text())
    chunks = m["chunks"]
    x = np.memmap(base / "pcm.bin", dtype="f", mode="c").reshape(-1, HOP * BLOCK)
    assert len(chunks) == len(x)
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as f:
        for i in range(0, len(x), batch):
            v = net(x[i : i + batch])
            if (
                v.shape[:2] != (min(batch, len(x) - i), BLOCK)
                or not np.isfinite(v).all()
            ):
                raise ValueError((part, src, v.shape))
            for j, (l, r, a, b) in enumerate(chunks[i : i + batch]):
                assert r - l == b - a
                v[j, a:b].astype("f2").tofile(f)
    tmp.replace(out)
    print(
        src,
        part,
        v.shape[-1],
        round(time.time() - t, 1),
        time.strftime("%T"),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(3)
    model = DogSED(args.assets, args.device)
    for part in args.parts:
        save_tracks(model, "canine", part, args.batch)
