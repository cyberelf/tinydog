"""Grouped, cross-fitted calibration. Models consume only acoustic scores and within-chunk context."""

import numpy as np
from audio4 import ROOT, M, R, digest, dump, loadjson
from catboost import CatBoostClassifier
from metrics import curve, report
from prep import metadata
from scipy.optimize import minimize
from scipy.special import expit

MODES = ("general", "expanded")
DEV = ("valid", "cal")
FOLDS = 5


def cat_path(mode, j):
    return M / (f"calibrate_{mode}_{j}.cbm")


def logistic(x, y, w):
    mu = x.mean(0)
    sig = x.std(0).clip(0.08)
    a = ((x - mu) / sig).clip(-6, 6)
    a = np.column_stack([a, np.ones(len(a))])

    def loss(v):
        z = a @ v
        pen = v.copy()
        pen[-1] = 0
        return (
            w @ (np.logaddexp(z, 0) - y * z) + 5 * pen @ pen,
            a.T @ ((expit(z) - y) * w) + 10 * pen,
        )

    res = minimize(
        loss,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400},
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return {"mu": mu.tolist(), "sigma": sig.tolist(), "weight": res.x.tolist()}


def apply_logistic(o, x):
    u = ((x - o["mu"]) / o["sigma"]).clip(-6, 6)
    return u @ o["weight"][:-1] + o["weight"][-1]


def groups():
    rng = np.random.default_rng(1948)
    fold = []
    ids = []
    counts = {}
    for p in DEV:
        d = metadata(p)
        r = d["ix"][:, 0]
        a, k = np.unique(d["group"][r], return_inverse=True)
        f = rng.permutation(len(a)) % FOLDS
        fold.append(f[k])
        ids.append(d["paths"][r])
        counts[p] = {str(n): int(j) for n, j in zip(a, f)}
    dump(R / "folds.json", counts)
    return np.concatenate(fold), np.concatenate(ids)


def data():
    from train import reference

    d = [dict(np.load(R / (p + "_evidence.npz"))) for p in DEV]
    a = {k: np.concatenate([v[k] for v in d]).astype("f8") for k in d[0]}
    label = [reference(k).max(1) > 0 for k in DEV]
    y = np.concatenate(label)
    house = np.arange(len(y)) >= len(label[0])
    fold, names = groups()
    return a, y, house, fold, names


def base_features(keys, mode):
    return sorted(k for k in keys if mode == "expanded" or "spec" not in k)


def matrix(a, names):
    return np.stack([a[k] for k in names], axis=1).astype("f8")


def crossfit(mode, a, y, house, fold):
    keys = base_features(a, mode)
    x = matrix(a, keys)
    # Weight by recording domain and class. A hard speech-only calibration subset
    # has a lower dog prior than the mixed household target.
    w = np.where(house, np.where(y, 1.55, 0.18), 1.0)
    heads = []
    linear = np.zeros(len(y))
    boost = np.zeros(len(y))
    for j in range(FOLDS):
        dev = fold == j
        train = ~dev
        head = logistic(x[train], y[train], w[train])
        linear[dev] = apply_logistic(head, x[dev])
        cat = CatBoostClassifier(
            depth=4,
            iterations=122,
            learning_rate=0.055,
            l2_leaf_reg=7,
            random_seed=2200 + j,
            allow_writing_files=False,
            thread_count=4,
            verbose=False,
            border_count=64,
        )
        cat.fit(x[train], y[train], sample_weight=w[train])
        boost[dev] = cat.predict(
            x[dev], prediction_type="RawFormulaVal", thread_count=2
        )
        cat.save_model(str(cat_path(mode, j)))
        heads.append(head)
    return {"keys": keys, "logistic": heads}, linear, boost


def apply_heads(a, heads, cats):
    x = matrix(a, heads["keys"])
    z = np.mean([apply_logistic(h, x) for h in heads["logistic"]], axis=0)
    t = np.mean(
        [
            cat.predict(x, prediction_type="RawFormulaVal", thread_count=2)
            for cat in cats
        ],
        axis=0,
    )
    return z, t


def proposals(mode, a, z, t):
    v4 = a["v4"]
    v5 = a["v5"]
    old = 0.60 * v4 + 0.40 * v5
    gain = 0.6 * a["v4gain"] + 0.4 * a["v5gain"]
    core = 0.7 * old + 0.3 * gain
    neural = (a["atst_general166"] + a["passt_general166"]) / 7
    tree = a["tree"] / 3.5
    pool = 0.50 * core + 0.34 * neural + 0.16 * tree
    results = {
        "previous": old,
        "normalized": core,
        "temporal": neural,
        "trees": tree,
        "combined": pool,
    }
    if mode == "expanded":
        expert = (
            0.55 * a["atst_special166"] / 3.5
            + 0.25 * a["spec_avg"] / 2
            + 0.20 * a["tree_special"] / 3.5
        )
        results = {
            "specialist": expert,
            "mixed": 0.56 * pool + 0.44 * expert,
            "prior": 0.67 * core + 0.33 * expert,
        }
        pool = 0.62 * pool + 0.38 * expert
    z = z / 3.25
    t = t / 3.25
    mixed = 0.5 * z + 0.5 * t
    results.update(
        linear=z,
        boost=t,
        stack=mixed,
        regularized=0.55 * pool + 0.45 * mixed,
        stable=0.40 * core + 0.30 * pool + 0.30 * mixed,
        boosted=0.4 * pool + 0.6 * t,
        anchored=0.5 * core + 0.25 * pool + 0.25 * z,
        averaged=0.25 * pool + 0.75 * mixed,
    )
    return results


def operating(q, y, house):
    # Joint P/R balance at exactly one threshold. Smooth the objective to
    # limit sensitivity to isolated near-ties and noisy boundary labels.
    grid = np.linspace(-1.5, 1.5, 601)
    values = []
    for h in (False, True):
        m = house == h
        pos = np.sort(q[m & y])
        neg = np.sort(q[m & ~y])
        tp = len(pos) - np.searchsorted(pos, grid)
        fp = len(neg) - np.searchsorted(neg, grid)
        precision = tp / np.maximum(tp + fp, 1)
        recall = tp / len(pos)
        f = 2 * tp / (len(pos) + tp + fp)
        values.append(0.55 * np.minimum(precision, recall) + 0.45 * f)
    obj = 0.56 * values[0] + 0.44 * values[1]
    smoothed = np.convolve(obj, np.ones(11) / 11, "same")
    idx = int(smoothed.argmax())
    cut = float(grid[idx])
    d = {
        p: report(q[house == h], y[house == h], cut) for p, h in zip(DEV, (False, True))
    }
    avg = 0
    for h in (False, True):
        _, pr, re, _ = curve(q[house == h], y[house == h])
        avg += 0.5 * float(pr @ np.diff(np.r_[0, re]))
    return {
        "threshold": cut,
        "dev": d,
        "ap": avg,
        "objective": float(0.76 * smoothed[idx] + 0.24 * avg),
    }


def clipview(q, y, house, names):
    ids, ii = np.unique(names, return_inverse=True)
    a = np.full(len(ids), -np.inf)
    b = np.zeros(len(ids), bool)
    c = b.copy()
    for dest, val in [(a, q), (b, y), (c, house)]:
        np.maximum.at(dest, ii, val)
    return a, b, c


def pick():
    a, y, house, fold, names = data()
    allres = {}
    cfg = {}
    cross = {}
    for mode in MODES:
        heads, z, t = crossfit(mode, a, y, house, fold)
        candidates = proposals(mode, a, z, t)
        results = {k: operating(q, y, house) for k, q in candidates.items()}
        choice = max(results, key=lambda k: results[k]["objective"])
        best = results[choice]
        q = candidates[choice]
        clips = operating(*clipview(q, y, house, names))
        allres[mode] = results
        cfg[mode] = {
            "name": choice,
            "threshold": best["threshold"],
            "clip": clips,
            "heads": heads,
        }
        cross[mode] = q
        print(
            mode,
            choice,
            round(best["threshold"], 4),
            [
                (p, round(d["precision"], 4), round(d["recall"], 4))
                for p, d in best["dev"].items()
            ],
            flush=True,
        )
    np.savez_compressed(
        R / "oof.npz", **cross, y=y, house=house, fold=fold, paths=names
    )
    dump(R / "candidates.json", allres)
    # Independent of the two historical test sets.
    cfg["primary"] = max(MODES, key=lambda k: allres[k][cfg[k]["name"]]["objective"])
    cfg["files"] = {
        str(p.relative_to(ROOT)): digest(p)
        for root in ("encoder", "models", "weights")
        for p in sorted((ROOT / root).glob("*"))
    }
    cfg["files"]["legacy.json"] = digest(ROOT / "legacy.json")
    dump(ROOT / "selection.json", cfg, exclusive=True)
    print("frozen", cfg["primary"], flush=True)


class Decision:
    def __init__(self, check=True):
        self.cfg = loadjson(ROOT / "selection.json")
        if check:
            for p, h in self.cfg["files"].items():
                if digest(ROOT / p) != h:
                    raise ValueError(p)
        self.cats = {
            k: [
                CatBoostClassifier().load_model(str(cat_path(k, j)))
                for j in range(FOLDS)
            ]
            for k in MODES
        }

    def predict(self, a):
        out = {}
        for k in MODES:
            cfg = self.cfg[k]
            z, t = apply_heads(a, cfg["heads"], self.cats[k])
            out[k] = proposals(k, a, z, t)[cfg["name"]]
        return out


if __name__ == "__main__":
    pick()
