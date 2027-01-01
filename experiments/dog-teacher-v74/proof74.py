"""Prove partition and marginal identities against exhaustive feasible paths."""

import json
from itertools import product

import numpy as np
import torch
from chain74 import CASES, RES, Model, path_logz, reference
from scipy.special import logsumexp


def verify():
    rng = np.random.default_rng(743)
    n = np.arange(1, 10)
    top = int(n.max())
    live = torch.tensor(np.arange(top)[:, None] < n)
    total = 0
    errors = []
    for k in range(5):
        u, r, d = [
            torch.tensor(rng.normal(size=live.shape), requires_grad=True)
            for _ in range(3)
        ]
        c = torch.tensor(rng.normal(size=len(n)), requires_grad=True)
        z = path_logz(u, r, d, c, live)
        grad = torch.autograd.grad(z.sum(), (u, r, d, c))
        truth = np.zeros(live.shape, dtype=bool)
        wanted = []
        for j, m in enumerate(n):
            y = np.asarray(
                [
                    x
                    for x in product([0, 1], repeat=m)
                    if "010" not in "".join(map(str, x))
                ],
                dtype="d",
            )
            total += len(y)
            start = (1 - y[:, :-1]) * y[:, 1:]
            end = y[:, :-1] * (1 - y[:, 1:])
            pos = y.max(1)
            energy = (
                y @ u[:m, j].detach().numpy()
                + start @ r[1:m, j].detach().numpy()
                + end @ d[1:m, j].detach().numpy()
                + pos * float(c[j].detach())
            )
            norm = logsumexp(energy)
            errors.append(abs(float(z[j].detach()) - norm))
            prob = np.exp(energy - norm)
            for a, b in zip(
                grad,
                [
                    y,
                    np.column_stack([np.zeros(len(y)), start]),
                    np.column_stack([np.zeros(len(y)), end]),
                ],
                strict=False,
            ):
                errors.append(np.max(np.abs(prob @ b - a[:m, j].numpy())))
                if a[m:, j].abs().sum() != 0:
                    raise ValueError("padding")
            errors.append(abs(float(grad[-1][j]) - prob @ pos))
            ix = rng.integers(len(y))
            truth[:m, j] = y[ix]
            wanted.append(energy[ix])
        ref = reference(u, r, d, c, torch.tensor(truth), live)
        errors.append(abs(ref.detach().numpy() - wanted).max())
    if max(errors) > 1.0e-10:
        raise ValueError("inexact")
    n = np.r_[1, 3, 12, 9, 19, 76]
    x = rng.normal(size=(n.sum(), 5))
    a = rng.normal(size=len(n))
    tests = 0
    for case in sorted(CASES):
        net = Model(x, a, n, case)
        theta = rng.normal(0, 0.18, size=sum(net.width))
        z = net.predict(theta)
        rev = Model(x[::-1].copy(), a[::-1].copy(), n[::-1].copy(), case).predict(theta)
        np.testing.assert_allclose(z, rev[::-1], atol=1e-6, rtol=0)
        single = np.concatenate(
            [
                Model(arr, a[i : i + 1], n[i : i + 1], case).predict(theta)
                for i, arr in enumerate(np.split(x, n.cumsum()[:-1]))
            ]
        )
        np.testing.assert_allclose(z, single, atol=1e-6, rtol=0)
        tests += len(z)
    stats = dict(
        paths=total, maximum_error=float(max(errors)), isolation_and_reverse=tests
    )
    print(stats, flush=True)
    RES.mkdir(exist_ok=True)
    (RES / "proof74.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
