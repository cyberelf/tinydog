"""Reference pass through four pretrained layers, and optimizer isolation."""

import mlx.core as mx
import numpy as np
import torch
from learning import save
from net38 import blocks, forward, init, loss
from specialist import Specialist, beats_mel
from tap38 import RES, D, N, encode, states


def check():
    torch.set_num_threads(2)
    torch.manual_seed(3803)
    mx.random.seed(3803)
    m = Specialist("beats", "cpu")
    wave = torch.randn(2, 160000) * 0.08
    wave[0, 89000:] = 0.0
    obs = encode(m, wave)
    with torch.no_grad():
        out = list(states(beats_mel(wave), m.enc, m.bias))[-1].numpy()
    del m
    train, fixed = init(3803, "fixed")
    metrics = {}
    for dt, limit in [(mx.float32, 0.0002), (mx.float16, 0.02)]:
        raw = mx.array(obs, dtype=dt)
        f = blocks(
            raw[:, : N * D].reshape(2, N, D), fixed["base"], fixed["attention"], {}
        )
        a = np.array(f).astype("f")
        rel = float(np.linalg.norm(a - out) / np.linalg.norm(out))
        print(str(dt), rel, float(abs(a - out).max()), flush=True)
        if not rel < limit:
            raise ValueError("encoder mismatch")
        metrics[str(dt)] = rel
    x = mx.array(obs, dtype=mx.float16)
    y = mx.random.bernoulli(0.35, shape=(2, 193)).astype(mx.float32)
    weights = mx.ones_like(y)
    wref = forward(train, fixed, x)[1]
    for mode in ("fixed", "rank", "tune", "mask"):
        if mode != "fixed":
            train, fixed = init(3803, mode)
        win = forward(train, fixed, x)[1]
        if float(mx.max(mx.abs(wref - win)).item()) > 1e-4:
            raise ValueError("unequal starts")
        v, g = mx.value_and_grad(
            lambda t, const=fixed, label=mode: loss(
                t, const, x, y, weights, label == "mask"
            )
        )(train)
        norms = {
            k: float(mx.sqrt(sum(mx.sum(h**2) for h in r.values())).item())
            for k, r in g.items()
            if r
        }
        print(mode, float(v.item()), norms, flush=True)
        expected = (
            {"head", "adapter"}
            if mode == "rank"
            else {"head"}
            if mode == "fixed"
            else {"head", "backbone"}
        )
        if set(norms) != expected or not all(
            np.isfinite(n) and n > 0 for n in norms.values()
        ):
            raise ValueError(mode)
        metrics[mode] = norms
    save(metrics, RES / "proof38.json")


if __name__ == "__main__":
    check()
