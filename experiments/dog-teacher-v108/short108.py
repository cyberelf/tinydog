"""Evaluate a frozen household SED network on self-contained prefixes.

The original CRNN runs both ways only within a completed, trailing slice.
Artificial zero context at its right edge never contains future audio.
"""

from pathlib import Path
import argparse
import time
import json
import numpy as np
import torch
from torch.nn import functional as F
from backbone import spectrum, transformer
from cache11 import index, waves
from specialist import Specialist, cnn_input, dense
from rolling103 import STEP, DEV, TRAIN, LOCKED, ends

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local108")
LENGTH = 25600
WIDTH = 30 + 3 * 20 + 2 * 512 + 2 * 768


def trailing(x, idx):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (LENGTH, 0)), LENGTH)[idx]


def patches(x, w, offset=0):
    n = x.shape[0]
    width = x.shape[-1] // 4
    if width + offset > 250 or offset < 0:
        raise ValueError("position")
    a = (
        x[:, 0, :, : 4 * width]
        .reshape(n, 64, width, 4)
        .transpose(1, 2)
        .reshape(n, width, 256)
    )
    return (
        F.linear(
            a, w["patch_embed.patch_embed.weight"], w["patch_embed.patch_embed.bias"]
        )
        + w["pos_embed"][:, 1 + offset : 1 + offset + width]
    )


@torch.inference_mode()
def forward(net, wave, pos=0):
    cnn = net.conv(cnn_input(wave).to(net.device, net.dt))
    x = spectrum(wave, "atst").to(net.device, net.dt)
    a = transformer(patches(x, net.enc, pos), net.enc, "atst").float().cpu()
    emb, score = a[:, :, :768], a[:, :, 768:]
    count = cnn.size(1)

    def resize(y):
        return F.adaptive_avg_pool1d(y.transpose(1, 2), count).transpose(1, 2)

    y = resize(score).to(net.device, net.dt)
    inputs = dense(torch.cat([cnn, y], -1), net.w, "cat_tf")
    state, _ = net.rnn(inputs.cpu().float())
    home = dense(state, net.output, "dense")[:, :, :10]
    return (
        home,
        state,
        resize(emb),
        resize(score[:, :, [*range(72, 86), 41, 43, 45, 46, 0, 132]]),
    )


def encode(net, wave, tail=5):
    if wave.shape[1] != LENGTH or tail not in (0, 5, 10):
        raise ValueError("slice")
    data = np.pad(wave, ((0, 0), (0, 1024 * tail)))
    a, b, c, d = forward(net, data)
    if a.shape[1] != 25 + tail:
        raise ValueError("length")

    def pack(x):
        h = x[:, :25]
        return h[:, -5:].amax(1), h[:, -5:].mean(1), h.mean(1)

    values = torch.cat([*pack(a), *pack(d), *pack(b)[1:], *pack(c)[1:]], dim=1).numpy()
    if (
        values.shape != (len(wave), WIDTH)
        or not np.isfinite(values).all()
        or np.max(abs(values)) > 64000
    ):
        raise ValueError("feature range")
    return values


def verify(net, tail):
    rng = np.random.default_rng(10801)
    test = rng.normal(size=(2, 160000)).astype("f") * 0.04
    t = net(test, None)["atst"]
    x = forward(net, test)[0].numpy()
    diff = float(np.max(abs(t - x)))
    if diff > 0.00001:
        raise ValueError(("full duration reference", diff))
    n = 65028
    a = (0.1 * rng.normal(size=n)).astype("f")
    stops = ends(n)
    u = trailing(a, stops)
    for j, v in enumerate(stops):
        np.testing.assert_array_equal(u[j], trailing(a[:v], np.array([v]))[0])
    y = a.copy()
    end = 32000
    y[end:] = rng.normal(size=n - end)
    v = trailing(y, stops)
    mask = stops <= end
    np.testing.assert_array_equal(u[mask], v[mask])
    aa = encode(net, u, tail)
    bb = encode(net, v, tail)
    delta = float(np.max(abs(aa[mask] - bb[mask])))
    separate = encode(net, u[:1], tail)
    ratio = float(np.linalg.norm(aa[:1] - separate) / np.linalg.norm(separate))
    if delta > 0.00001 or np.max(abs(aa[~mask] - bb[~mask])) <= 0 or ratio > 0.01:
        raise ValueError(("causality", delta, ratio))
    return dict(
        standard_max=diff,
        earlier=int(mask.sum()),
        later=int((~mask).sum()),
        earlier_max=delta,
        single=ratio,
    )


def run(net, p, batch, tail):
    n = np.array([a[1] for a in index(p)["files"]])
    c = (n + STEP - 1) // STEP
    root = TMP / str(tail)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (p + ".npy")
    temp = root / (p + ".tmp.npy")
    marker = root / (p + ".json")
    old = 0
    if marker.exists():
        cfg = json.loads(marker.read_text())
        if cfg["device"] != net.device or cfg["batch"] != batch:
            raise ValueError("changed settings")
        old = cfg["files"]
    shape = (int(c.sum()), WIDTH)
    if dest.exists():
        if old != len(n) or np.load(dest, mmap_mode="r").shape != shape:
            raise ValueError("cache")
        return
    output = np.lib.format.open_memmap(
        temp, mode="r+" if old else "w+", dtype="f2", shape=shape
    )
    if output.shape != shape:
        raise ValueError("shape")
    t = time.time()
    pending = []
    pos = int(c[:old].sum())

    def flush():
        nonlocal pos
        if not pending:
            return
        x = np.vstack(pending)
        for i in range(0, len(x), batch):
            v = encode(net, x[i : i + batch], tail)
            output[pos : pos + len(v)] = v
            pos += len(v)
        pending.clear()

    for i, (_, x) in enumerate(waves(p)):
        if i < old:
            continue
        if len(x) != n[i]:
            raise ValueError("mismatch")
        pending.append(trailing(x, ends(len(x))))
        if sum(map(len, pending)) >= batch * 2:
            flush()
        if i == old or (i + 1) % 48 == 0 or i + 1 == len(n):
            flush()
            if pos != c[: i + 1].sum():
                raise ValueError("ticks")
            output.flush()
            marker.with_suffix(".tmp").write_text(
                json.dumps(dict(files=i + 1, device=net.device, batch=batch))
            )
            marker.with_suffix(".tmp").replace(marker)
            print(
                p,
                tail,
                i + 1,
                len(n),
                pos,
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
    if pos != len(output):
        raise ValueError("coverage")
    del output
    temp.replace(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", choices=[*TRAIN, *DEV, *LOCKED])
    ap.add_argument("--tail", type=int, choices=(0, 5, 10), default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    a = ap.parse_args()
    torch.set_num_threads(2)
    net = Specialist("atst", a.device)
    check = verify(net, a.tail)
    print("checks", check, flush=True)
    RES.mkdir(exist_ok=True)
    (RES / f"proof108_{a.device}_{a.tail}.json").write_text(
        json.dumps(check, indent=2) + "\n"
    )
    for p in a.parts:
        run(net, p, a.batch, a.tail)
