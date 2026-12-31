"""Keep the recurrent input of a DESED BEATs specialist before class prediction.
Reference and pooled token paths share the original waveform and CNN.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from specialist import Specialist, beats, beats_mel, cnn_input, dense
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
D = 256
COUNT = 156


@torch.inference_mode()
def encode(model, x):
    device = model.device
    c = model.conv(cnn_input(x).to(device, model.dt))
    v = beats(beats_mel(x).to(device, model.dt), model.enc, model.bias)
    j = torch.floor((torch.arange(COUNT) + 0.5) * v.shape[1] / COUNT).long()
    near = v.index_select(1, j.to(device))
    pooled = (
        F.adaptive_avg_pool1d(v.float().cpu().transpose(1, 2), COUNT)
        .transpose(1, 2)
        .to(device, model.dt)
    )
    u = torch.stack(
        [dense(torch.cat([c, q], -1), model.w, "cat_tf") for q in [near, pooled]], -1
    )
    return u.float().cpu()


def check(model):
    torch.manual_seed(3203)
    wave = torch.randn(2, 160000) * 0.06
    wave[:, 91000:] = 0.0
    with torch.inference_mode():
        original = model(wave, None)["beats"]
        x = encode(model, wave)
        hidden, _ = model.rnn(x[:, :, :, 0].contiguous())
        z = dense(hidden, model.output, "dense")[:, :, :10].numpy()
        err = float(np.max(np.abs(original - z)))
        if err > 1.0e-4:
            raise ValueError(("reference", err))
        print(
            "max logit difference",
            err,
            "pooled contrast",
            float((x[..., 0] - x[..., 1]).abs().mean()),
            flush=True,
        )


def read(p):
    size = len(index(p)["chunks"])
    return np.memmap(
        CACHE / p / "pre32.bin", mode="r", dtype="f2", shape=(size, COUNT, D, 2)
    )


def write(p, model, batch):
    n = len(index(p)["chunks"])
    root = CACHE / p
    final = root / "pre32.bin"
    size = COUNT * D * 2 * 2
    if final.exists():
        if final.stat().st_size != n * size:
            raise ValueError("file size")
        return
    wav = np.memmap(root / "pcm.bin", mode="c", dtype="f").reshape(-1, 160000)
    if len(wav) != n:
        raise ValueError("pcm length")
    tmp = final.with_suffix(".part")
    begin = tmp.stat().st_size // size if tmp.is_file() else 0
    start = time.time()
    print(p, n, begin, time.strftime("%T"), flush=True)
    with tmp.open("ab") as f:
        f.truncate(begin * size)
        for i in range(begin, n, batch):
            raw = encode(model, wav[i : i + batch]).numpy()
            h = raw.astype("f2")
            if not np.isfinite(h).all():
                raise ValueError("invalid representation")
            h.tofile(f)
            done = i + len(h)
            if i == begin or (i - begin) % (24 * batch) == 0 or done == n:
                print(
                    p,
                    done,
                    n,
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    if tmp.stat().st_size != size * n:
        raise ValueError("frame shape")
    tmp.replace(final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = Specialist("beats", args.device)
    check(model)
    for name in args.parts:
        write(name, model, args.batch)
