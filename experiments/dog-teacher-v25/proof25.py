"""Exhaustive comparisons for tiny chains plus gradient, padding and device tests."""

import argparse
from itertools import product

import torch
from cells25 import RES
from lattice25 import crf, factors, hazard
from learning import save


def brute(x, mask, mode, widths):
    if mode == "crf":
        mats = factors(x, mask)
    else:
        a = torch.sigmoid(x[:, :, 0] - 3.0)
        b = torch.sigmoid(x[:, :, 1] - 1.0)
        mats = torch.stack([1.0 - a, a, b, 1.0 - b], -1).reshape(*a.shape, 2, 2)
    out = []
    for row, m in zip(mats, mask, strict=True):
        size = int(m.sum())
        bits = torch.tensor(list(product([0, 1], repeat=size)))
        prev = torch.cat([torch.zeros_like(bits[:, :1]), bits[:, :-1]], 1)
        weights = row[torch.arange(size)[None, :], prev, bits].prod(1)
        p = weights / weights.sum()
        for h in widths:
            for j in range(size - h + 1):
                out.append(p[bits[:, j : j + h].any(1)].sum())
    return torch.stack(out)


def get(x, mask, mode, widths):
    q = (crf if mode == "crf" else hazard)(x, mask, widths)[0].sigmoid()
    out = []
    for a, m in zip(q, mask, strict=True):
        n = int(m.sum())
        for j, h in enumerate(widths):
            if n >= h:
                out.extend(a[: n - h + 1, j])
    return torch.stack(out)


def check(device):
    torch.manual_seed(2507)
    widths = (1, 2, 5, 10)
    m = torch.arange(11)[None, :] < torch.tensor([1, 4, 6, 10, 11])[:, None]
    x = (
        torch.randn((len(m), m.shape[1], 3), dtype=torch.double, requires_grad=True)
        * 1.5
    )
    result = {}
    for mode in ["hazard", "crf"]:
        ref = brute(x, m, mode, widths)
        v = get(x, m, mode, widths)
        err = float((v - ref).detach().abs().max())
        scale = torch.randn_like(v)
        grad = lambda z: torch.autograd.grad(z @ scale, x, retain_graph=True)[0]
        diff = float(abs(grad(v) - grad(ref)).max())
        if err > 2.0e-7 or diff > 2.0e-6:
            raise AssertionError((mode, err, diff))
        y = x.detach().float().to(device).requires_grad_()
        check = get(y, m.to(device), mode, widths)
        dev_err = float(abs(check.detach().cpu() - ref.detach()).max())
        grad_err = float(
            abs(
                torch.autograd.grad(check @ scale.float().to(device), y)[0].cpu()
                - grad(ref)
            ).max()
        )
        if not (dev_err < 5e-5 and grad_err < 0.0002):
            raise AssertionError((dev_err, grad_err))
        result[mode] = dict(
            exact=err,
            derivative=diff,
            device=dev_err,
            device_gradient=grad_err,
            queries=len(ref),
        )
    print(device, result, flush=True)
    save(result, RES / ("proof25_" + device + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    check(ap.parse_args().device)
