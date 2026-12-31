"""Factor dog presence and event timing, then calibrate on held-out recordings."""

import numpy as np
from fit12 import RES, boundaries, lab, load
from gate11 import split
from learning import report, save
from scipy.optimize import minimize
from scipy.special import expit

FILE = "scene_full_curated scene_mobile_curated s12_tag s12_ced s12_wild lin12_dogs lin12_dogs_plus s12_cat s12_kitty lin12_cats_plus".split()
TIME = "w12_aux w12_near w12_all w12_strict w12_event w12_veto w12_ced w12_edge extend_room full_conditional full_near join12_room shift12_room".split()
CATS = {"s12_cat", "s12_kitty", "lin12_cats_plus"}
GRID = np.arange(-44, 45) * 0.05


def matrix(p, columns):
    return (
        np.column_stack([(-1 if k in CATS else 1) * load(p, k) for k in columns])
        .clip(-7, 7)
        .astype("d")
    )


def fit(x, y, w, prior, ridge=0.008):
    w = w / w.sum()

    def diff(theta):
        b = theta[0]
        u = theta[1:]
        z = b + x @ u
        penalty = ridge * ((u - prior) @ (u - prior) + 0.024 * b * b)
        objective = w @ (np.logaddexp(z, 0) - z * y) + penalty
        r = w * (expit(z) - y)
        return objective, np.r_[
            r.sum() + 2 * ridge * 0.024 * b, x.T @ r + 2 * ridge * (u - prior)
        ]

    q = minimize(
        diff,
        np.r_[0.0, prior],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0)] + [(0.0, 1.75)] * len(prior),
    )
    if not q.success:
        raise RuntimeError(q.message)
    return q.x


def scores(x, params):
    return params[0] + x @ np.asarray(params[1:])


def adjust(z, g, style):
    if style == "joint":
        return z + g - np.logaddexp(0, np.logaddexp(z, g))
    if style == "bounded":
        return np.minimum(z, 1.5 * g + 0.55)
    if style == "soft":
        return z + 0.86 * np.minimum(g - 0.25, 0)
    if style == "blend":
        return z + 0.42 * np.clip(g, -5.0, 1.5)
    if style == "guard":
        return np.where(g < -0.45, -14, z)
    raise ValueError(style)


def infer(p, rule):
    g, _ = boundaries(p)
    a = scores(matrix(p, rule["scene"]), rule["file"])
    z = scores(matrix(p, rule["local"]), rule["window"])
    return adjust(z, a[g], rule["style"]) - rule["cut"]


def measures(y, z):
    tp = y.sum() - np.searchsorted(np.sort(z[y]), GRID)
    fp = (~y).sum() - np.searchsorted(np.sort(z[~y]), GRID)
    p = tp / np.maximum(1, tp + fp)
    r = tp / y.sum()
    return np.minimum(p, r), 2 * tp / (tp + fp + y.sum()), r


def threshold(z, y, t, w, absent):
    m, f, _ = measures(y, z)
    _, u, r = measures(w, t)
    fp = len(absent) - np.searchsorted(np.sort(absent), GRID)
    objective = (
        0.5 * m + 0.5 * f + 0.08 * u - 0.27 * np.maximum(0, 0.98 - r) - 0.00012 * fp
    )
    return float(GRID[3 + np.argmax(np.convolve(objective, np.ones(7) / 7, "valid"))])


def evaluate(name="factor12", scene=FILE, local=TIME):
    cy = lab("cal", "dog")
    wy = lab("weak", "dog")
    y = lab("cal", "broad")
    g, st = boundaries("cal")
    h, ss = boundaries("weak")
    fc, fw = split(cy), split(wy)
    ac, aw = [matrix(p, scene) for p in ("cal", "weak")]
    lc, lw = [matrix(p, local) for p in ("cal", "weak")]
    a = np.row_stack([ac, aw])
    label = np.r_[cy, wy]
    prior = np.array([float(k not in CATS) for k in scene])
    prior /= prior.sum()
    q = np.array(
        [1.55 if k in ("w12_aux", "w12_all", "w12_strict") else 0.85 for k in local]
    )
    q /= q.sum()
    bank = {}
    using = {}
    for fold in [*range(5), -1]:
        c, w = fc != fold, fw != fold
        ix = np.r_[c, w]
        scale = np.r_[1.15 * np.ones(len(cy)), np.ones(len(wy))]
        f = fit(a[ix], label[ix], scale[ix], prior, 0.005)
        cgate = scores(ac, f)
        wgate = scores(aw, f)
        # No training window inherits a weak positive class.
        for mode, wt in [("full", 1.0), ("near", 0.08), ("conditional", 0.0)]:
            weight = np.where(cy[g], 1.0, wt)
            j = c[g] & (weight > 0)
            coeff = fit(lc[j], y[j], weight[j], q, 0.007)
            cs = scores(lc, coeff)
            ws = scores(lw, coeff)
            for style in ("joint", "soft", "blend", "guard", "bounded"):
                key = mode + "_" + style
                u = adjust(cs, cgate[g], style)
                v = adjust(ws, wgate[h], style)
                t = np.maximum.reduceat(v, ss)
                cut = threshold(u[c[g]], y[c[g]], t[w], wy[w], v[(w & ~wy)[h]])
                if fold == -1:
                    using[key] = dict(
                        scene=scene,
                        local=local,
                        style=style,
                        cut=cut,
                        file=f.tolist(),
                        window=coeff.tolist(),
                    )
                else:
                    x, b, history = bank.setdefault(
                        key, (np.full_like(cs, np.nan), np.full_like(ws, np.nan), [])
                    )
                    x[~c[g]] = u[~c[g]] - cut
                    b[~w[h]] = v[~w[h]] - cut
                    history.append(cut)
    results = {}
    for key, (z, t, cuts) in bank.items():
        assert np.isfinite(z).all() and np.isfinite(t).all()
        cal = report(y, z >= 0)
        weak = report(wy, np.maximum.reduceat(t, ss) >= 0)
        neg = int(((t >= 0) & ~wy[h]).sum())
        rating = (
            0.5 * min(cal["precision"], cal["recall"])
            + 0.5 * cal["f1"]
            + 0.08 * weak["f1"]
            - 0.27 * max(0, 0.98 - weak["recall"])
            - 0.00012 * neg
        )
        results[key] = dict(
            cal=cal,
            weak=weak,
            negative_windows=neg,
            rank=rating,
            cuts=cuts,
            rule=using[key],
        )
    ranked = sorted(results, key=lambda k: -results[k]["rank"])
    for k in ranked[:7]:
        r = results[k]
        print(
            name,
            k,
            *["%.2f" % (100 * r["cal"][i]) for i in ("precision", "recall", "f1")],
            r["weak"]["fp"],
            r["weak"]["fn"],
            r["negative_windows"],
            flush=True,
        )
    save(dict(primary=ranked[0], order=ranked, rules=results), RES / (name + ".json"))


if __name__ == "__main__":
    evaluate()
