"""Conditional random field over physically feasible decisions with a once-per-file potential."""

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("mark74")
CASES = {
    "independent",
    "duration",
    "transition",
    "scene",
    "complete",
    "sparse",
    "precision",
    "recall",
}


def path_logz(u, up, down, bonus, live):
    # State 0 has no dog yet, 1 already finished a run.
    # State 2 is the first of at least two positive windows, except at file end.
    # State 3 allows exiting a positive run, including a positive first window.
    done = first = torch.full_like(bonus, -1.0e5)
    active = u[0] + bonus
    for j in range(1, len(u)):
        follow = torch.logaddexp(done, active + down[j])
        start = torch.logaddexp(bonus, done) + u[j] + up[j]
        stay = torch.logaddexp(first, active) + u[j]
        done = torch.where(live[j], follow, done)
        first = torch.where(live[j], start, first)
        active = torch.where(live[j], stay, active)
    return torch.logsumexp(
        torch.stack([torch.zeros_like(bonus), done, first, active]), 0
    )


def reference(u, up, down, bonus, y, live):
    pos = y & live
    start = pos[1:] & ~pos[:-1]
    stop = ~pos[1:] & pos[:-1] & live[1:]
    return (
        (u * pos).sum(0)
        + (up[1:] * start + down[1:] * stop).sum(0)
        + bonus * pos.any(0)
    )


def matrices(raw, scene, n):
    z = np.clip(raw.astype("d"), -10, 10) / 3.0
    scene = np.clip(scene.astype("d"), -10, 10) / 3.0
    i = np.arange(len(z))
    g = np.repeat(np.arange(len(n)), n)
    st = n.cumsum() - n
    stop = st + n
    if len(g) != len(z) or n.min() < 1 or len(n) != len(scene):
        raise ValueError("length")
    prev = (i - 1).clip(st[g], None)
    nex = (i + 1).clip(None, stop[g] - 1)
    mean = z.mean(1)
    hi = np.maximum.reduceat(mean, st)
    low = np.minimum.reduceat(mean, st)
    mix = np.add.reduceat(mean, st) / n
    spread = z.std(1)
    equal = (z > 0).mean(1)
    edge = (prev == i) | (nex == i)
    a, b = mean[prev], mean[nex]
    compact = np.column_stack(
        [np.ones(len(z)), z, mean.clip(-1, 1), spread, edge, edge * mean, scene[g]]
    )
    extra = np.column_stack(
        [
            z.clip(-1, 1),
            mean - hi[g],
            mean - low[g],
            np.abs(mean),
            spread * mean,
            equal,
            hi[g].clip(-1, 1),
            scene[g].clip(-1, 1),
            mix[g].clip(-1, 1),
            np.minimum(a, b),
            np.maximum(a, b),
            np.abs(a - b),
            np.minimum(a, b).clip(-1, 1),
            np.maximum(a, b).clip(-1, 1),
        ]
    )

    def change(off, on):
        delta = z[on] - z[off]
        return np.column_stack(
            [
                np.ones(len(z)),
                delta,
                delta.mean(1).clip(-1, 1),
                np.abs(delta).mean(1),
                mean[on],
                mean[off],
                mean[on].clip(-1, 1),
                mean[off].clip(-1, 1),
                spread[on],
                spread[off],
                equal[on],
                equal[off],
                scene[g],
                edge[on],
                edge[off],
            ]
        )

    file = np.column_stack(
        [
            np.ones(len(n)),
            scene,
            scene.clip(-1, 1),
            hi,
            low,
            mix,
            hi - mix,
            np.log1p(n) / 3.0,
            np.maximum.reduceat(z, st),
        ]
    )
    return g, st, compact, extra, change(prev, i), change(i, prev), file


class Model:
    def __init__(self, raw, scene, n, case):
        if case not in CASES:
            raise ValueError(case)
        g, st, x, t, r, f, a = matrices(raw, scene, n)
        self.n = n
        self.starts = st
        self.g = g
        self.case = case
        self.chain = case != "independent"
        if case in {"complete", "sparse", "precision", "recall"}:
            x = np.column_stack([x, t])
        if case in {"independent", "duration"}:
            r, f = r[:, :1], f[:, :1]
        if case in {"independent", "duration", "transition"}:
            a = a[:, :0]
        self.x, self.r, self.f, self.a = [
            torch.tensor(q, dtype=torch.float64) for q in (x, r, f, a)
        ]
        self.width = x.shape[1], r.shape[1], a.shape[1]
        seq = np.arange(n.max())[:, None]
        self.live = torch.tensor(seq < n)
        self.at = torch.tensor(np.minimum(seq, n - 1) + st, dtype=torch.long)
        self.at0 = torch.tensor(np.arange(len(g)) - st[g])
        self.groups = torch.tensor(g)

    def energies(self, theta):
        x, b, a = torch.split(theta, self.width)
        u = self.x @ x
        return u[self.at], (self.r @ b)[self.at], (self.f @ b)[self.at], self.a @ a

    def fit(self, y, w, steps=400):
        if len(y) != len(self.g) or len(w) != len(y):
            raise ValueError("target")
        target = torch.tensor(y, dtype=torch.bool)[self.at] & self.live
        bad = (~target[:-2] & target[1:-1] & ~target[2:] & self.live[2:]).sum()
        if bad:
            raise ValueError("impossible path")
        w = np.asarray(w, "d")
        if np.any(np.abs(w - w[self.starts][self.g]) > 1e-7):
            raise ValueError("sequence weights")
        weight = torch.tensor(w[self.starts])
        penalty = 36.0 if self.case == "sparse" else 4.0

        def func(param):
            theta = torch.tensor(param, dtype=torch.float64, requires_grad=True)
            u, r, f, c = self.energies(theta)
            if self.chain:
                # Increase the cost of an incorrectly active or missing window.
                if self.case == "precision":
                    u = u + 0.55 * (~target)
                if self.case == "recall":
                    u = u - 0.55 * target
                z = path_logz(u, r, f, c, self.live)
                ref = reference(u, r, f, c, target, self.live)
                loss = z - ref
            else:
                loss = (
                    (torch.nn.functional.softplus(u) - u * target).mul(self.live).sum(0)
                )
            obj = loss @ weight + 0.5 * penalty * theta.square().sum()
            grad = torch.autograd.grad(obj, theta)[0]
            return float(obj.detach()), grad.numpy()

        first = np.zeros(sum(self.width))
        first[1 : 1 + 5] = 0.4
        start = func(first)[0]
        res = minimize(
            func,
            first,
            jac=True,
            method="BFGS",
            options={"maxiter": steps, "gtol": 2.0e-4},
        )
        if res.fun >= start or not np.isfinite(res.x).all():
            raise ValueError("fit")
        return res.x, dict(
            start=start,
            final=float(res.fun),
            steps=int(res.nit),
            converged=bool(res.success),
            gradient=float(np.max(abs(res.jac))),
        )

    def predict(self, theta):
        u, r, f, c = self.energies(torch.tensor(theta, dtype=torch.float64))
        if not self.chain:
            return u[self.at0, self.groups].numpy()
        u = u.detach().requires_grad_(True)
        z = path_logz(u, r, f, c, self.live)
        p = torch.autograd.grad(z.sum(), u)[0][self.at0, self.groups]
        scores = torch.logit(p.clamp(1.0e-6, 1.0 - 1.0e-6)).numpy()
        if len(scores) != len(self.g) or not np.isfinite(scores).all():
            raise ValueError("scores")
        return scores
