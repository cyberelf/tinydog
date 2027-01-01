"""Differentiate a smoothed quantile gap for the two hard tails of the score distribution."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("tails77")


def quantile(z, w, level, temp):
    if not 0 < level < 1 or temp <= 0 or len(z) == 0:
        raise ValueError("quantile domain")

    def error(b):
        return w @ expit((b - z) / temp) - level

    b = brentq(error, np.min(z) - 32.0 * temp, np.max(z) + 32.0 * temp, xtol=1.0e-11)
    p = expit((b - z) / temp)
    density = w * p * (1.0 - p)
    mass = density.sum()
    if not mass > 1.0e-14:
        raise ValueError("saturated")
    return b, density / mass


def setup(y, w):
    if not np.isin(y, [0, 1]).all() or np.min(w) <= 0:
        raise ValueError("weight")
    work = []
    for f in [y == 1, y == 0]:
        ids = np.flatnonzero(f)
        if not len(ids):
            raise ValueError("need both labels")
        work.append((ids, w[f] / w[f].sum()))
    return work


def gap(x, indices, tail, temp):
    grad = np.zeros_like(x)
    val = 0.0
    for (i, w), p, d in zip(indices, (0.05, 1 - tail), (1.0, -1.0), strict=True):
        a, g = quantile(x[i], w, p, temp)
        grad[i] = d * g
        val += d * a
    return val, grad


def objective(z, y, w, idx, tail, temp, strength):
    main = w @ (np.logaddexp(0.0, z) - y * z)
    derivative = w * (expit(z) - y)
    if strength:
        sep, grad = gap(z, idx, tail, temp)
        # Encourage a one-logit gap, with less pressure once it is achieved.
        main += strength * np.logaddexp(0.0, 1.0 - sep)
        derivative -= strength * expit(1.0 - sep) * grad
    return main, derivative


def fit(x, y, w, tail, temp, strength, start=None):
    y = y.astype("d")
    w = w.astype("d") / w.sum()
    idx = setup(y, w)
    reg = 0.0025

    def func(v):
        z = x @ v[1:] + v[0]
        loss, dz = objective(z, y, w, idx, tail, temp, strength)
        return loss + 0.5 * reg * (v[1:] @ v[1:]), np.r_[dz.sum(), dz @ x + reg * v[1:]]

    if start is None:
        start = np.zeros(x.shape[1] + 1)
    initial = func(start)[0]
    res = minimize(
        func,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 140, "maxcor": 18, "ftol": 1.0e-10, "gtol": 1.0e-6},
    )
    if res.fun > initial + 1.0e-8 or not np.isfinite(res.x).all():
        raise ValueError("optimization")
    z = x @ res.x[1:] + res.x[0]
    a, g = gap(z, idx, tail, temp)
    return res.x, dict(
        initial=float(initial),
        loss=float(res.fun),
        gap=float(a),
        steps=int(res.nit),
        converged=bool(res.success),
        gradient=float(np.max(abs(res.jac))),
    )


def proof():
    rng = np.random.default_rng(7707)
    errors = []
    total = 0
    for n in [4, 50, 183]:
        y = rng.integers(0, 2, size=n).astype("d")
        y[:2] = [0.0, 1.0]
        w = rng.uniform(0.05, 1, size=n)
        w /= w.sum()
        groups = setup(y, w)
        for z in [np.zeros(n), rng.normal(size=n), rng.normal(0, 4, size=n)]:
            for tail in [0.005, 0.05]:
                for t in [0.4, 1.0]:
                    val, d = objective(z, y, w, groups, tail, t, 0.04)
                    actual = gap(z, groups, tail, t)
                    shifted = gap(z + 2.0, groups, tail, t)
                    errors.extend([abs(actual[0] - shifted[0]), abs(actual[1].sum())])
                    for i in rng.choice(n, min(12, n), replace=False):
                        q = np.zeros(n)
                        q[i] = 1.0e-5

                        def use(b):
                            return objective(b, y, w, groups, tail, t, 0.04)[0]

                        errors.append(abs(d[i] - (use(z + q) - use(z - q)) / 2.0e-5))
                        total += 1
    if max(errors) > 1.0e-6:
        raise ValueError("gradient")
    return dict(derivatives=total, max_error=float(max(errors)))
