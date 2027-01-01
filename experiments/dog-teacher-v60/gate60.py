"""Learn when to listen to another expert. Use only externally predicted scores."""

from pathlib import Path

import numpy as np
from cache11 import CACHE
from fit12 import boundaries
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
GROUPS = {
    "text": ["58_plus", "58_semantic", "58_combined", "54_plus"],
    "timing": ["57_edge_joint", "57_edge_local", "57_scores_joint", "57_binary"],
    "transfer": ["53_separate", "53_transfer", "53_base"],
    "memory": ["59_contrast", "59_match", "59_change", "59_vote"],
    "crop": ["45_plus", "45_hybrid", "45_delta", "45_one"],
    "adapt": ["48_rank", "48_tune", "48_edges", "48_fixed"],
}
EXTRA = {
    "valid": {
        "mask": ["46_isolate", "46_mask", "46_plus", "46_solo"],
        "beats": ["38_tune", "38_rank", "38_mask", "38_fixed"],
    },
    "cal": {
        "listened": ["56_clear_heard", "56_extended_heard", "19_review"],
        "separated": ["39more_raw", "39more_guard", "39more_tracks", "39more_attend"],
    },
}


def specs(p):
    return {**GROUPS, **EXTRA["valid" if p == "valid" else "cal"]}


def load(p):
    g, st = boundaries(p)
    n = np.bincount(g)
    prefix = "b" if p == "valid" else "w"
    out = {}
    for k, keys in specs(p).items():
        q = np.column_stack(
            [np.load(CACHE / p / (prefix + s + ".npy")) for s in keys]
        ).astype("f")
        if len(q) != len(g) or not np.isfinite(q).all():
            raise ValueError(k)
        out[k] = q.clip(-8, 8)
    return out, n


def geometry(n):
    g = np.repeat(np.arange(len(n)), n)
    st = n.cumsum() - n
    idx = np.arange(len(g))
    left = np.maximum(idx - 1, st[g])
    right = np.minimum(idx + 1, st[g] + n[g] - 1)
    return g, st, left, right


def modes(groups):
    return [
        "anchor",
        *groups,
        "linear",
        "conditional",
        "cautious",
        "pooled",
        "negative",
    ]


def design(x, n, score):
    g, st, l, r = geometry(n)
    z = np.nan_to_num(score, nan=0.0).clip(-7, 7)
    a = np.add.reduceat(z, st)[g] / n[g]
    top = np.maximum.reduceat(z, st)[g]
    presence = expit(1.1 * top - 0.7)
    before, after = expit(z[l]), expit(z[r])
    edge = before + after - 2 * before * after
    core = before * after
    lowest = (1 - before) * (1 - after)
    near = 4 * expit(z) * expit(-z)
    # Smooth contextual gates. No feature involves a window's reference label.
    regime = np.column_stack([edge, core, lowest, 1.0 - presence, near])
    result = {}
    for name, m in x.items():
        logit = m.mean(1)
        hi = np.maximum.reduceat(logit, st)[g]
        mu = np.add.reduceat(logit, st)[g] / n[g]
        # Compare absolute activity, within-recording prominence, and
        # temporal differences. Clip each quantity to bound outlier influence.
        vote = np.tanh((logit - 0.8 * z) / 2.5)
        local = np.tanh(((logit - mu) - 0.8 * (z - a)) / 2.5)
        tempo = np.tanh(
            ((logit - 0.5 * (logit[l] + logit[r])) - 0.8 * (z - 0.5 * (z[l] + z[r])))
            / 2.5
        )
        diff = np.column_stack(
            [
                vote,
                local,
                tempo,
                np.tanh((hi - 0.8 * top) / 3.0),
                np.tanh((logit - hi + 0.8 * (top - z)) / 3.0),
                np.tanh(m.std(1) / 2.0) * vote,
            ]
        )
        cond = np.column_stack(
            [vote[:, None] * regime, local[:, None] * regime, tempo * edge]
        )
        result[name] = np.column_stack([diff, 0.82 * cond])
    reg = np.column_stack([np.ones(len(z)), edge, core, lowest, 1 - presence]) * 0.4
    result["linear"] = np.column_stack([reg, *[t[:, :6] for t in result.values()]])
    conditional = np.column_stack([reg, *[result[k] for k in x]])
    result["conditional"] = conditional
    result["cautious"] = conditional * near[:, None]
    result["pooled"] = np.column_stack([reg, np.mean([result[k] for k in x], 0)])
    # Matched offset control lacking all alternative model scores.
    result["negative"] = reg
    return result


def solve(x, z, y, include, source, scale):
    # Total loss is normalized by source weight. The relatively small number
    # of parameters can learn either sign but no update can exceed 1.5 logits.
    a = x[include].astype("d")
    v = z[include].clip(-9, 9)
    t = y[include].astype("d")
    w = source[include].astype("d")
    w /= w.sum()

    def fun(beta):
        u = v + a @ beta
        return (
            (np.logaddexp(u, 0) - u * t) @ w + 0.5 * scale * (beta @ beta),
            ((expit(u) - t) * w) @ a + scale * beta,
        )

    opt = minimize(
        fun,
        np.zeros(a.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-10, "gtol": 1.0e-7, "maxiter": 120},
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(opt.message)
    return opt.x


def blend(x, n, z, train, evaluate, y, make_weights, alpha=0.012):
    if np.any(train & evaluate) or not np.isfinite(z[train | evaluate]).all():
        raise ValueError("overlap")
    g = np.repeat(np.arange(len(n)), n)
    if np.intersect1d(g[train], g[evaluate]).size:
        raise ValueError("file overlap")
    bank = design(x, n, z)
    out = [np.zeros(evaluate.sum())]
    for k in modes(x)[1:]:
        a = bank[k]
        reg = alpha * (1.8 if k in ("linear", "conditional", "cautious") else 1.0)
        coef = solve(a, z, y, train, make_weights, reg)
        out.append((a[evaluate] @ coef).clip(-1.5, 1.5))
    return np.stack(out)


def proof():
    rng = np.random.default_rng(6007)
    n = np.array([1, 3, 19, 2, 5, 7, 4, 11])
    x = {k: rng.normal(size=(n.sum(), 4)) for k in ("clean", "extra")}
    z = rng.normal(size=n.sum())
    y = rng.random(len(z)) < expit(z)
    t = np.repeat(np.arange(len(n)) < 5, n)
    a = blend(x, n, z, t, ~t, y, np.ones(len(z)))
    y[~t] = ~y[~t]
    b = blend(x, n, z, t, ~t, y, np.ones(len(z)))
    np.testing.assert_array_equal(a, b)
    r = design(x, n, z)
    s = design({k: v[::-1] for k, v in x.items()}, n[::-1], z[::-1])
    for k in r:
        np.testing.assert_allclose(r[k], s[k][::-1], atol=1.0e-6)
    print("targets masked and temporal reversal checked", flush=True)


if __name__ == "__main__":
    proof()
