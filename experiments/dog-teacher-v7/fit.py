"""Cross-fit a score corrector and select all operating points on development groups."""

import hashlib, json
from pathlib import Path
from catboost import CatBoostClassifier
import numpy as np
from metrics import report
from branch import cat_guard


ROOT = Path(__file__).resolve().parent


def train(x, y, g, home):
    oof = np.zeros(len(y))
    for i in range(5):
        tr = g != i
        wt = np.where(home, 1, 2.5)
        model = CatBoostClassifier(
            iterations=190,
            depth=4,
            l2_leaf_reg=6,
            learning_rate=0.065,
            random_seed=93 + i,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x[tr], y[tr].astype(int), sample_weight=wt[tr])
        model.save_model("fold%d.cbm" % i)
        oof[~tr] = model.predict(x[~tr], prediction_type="RawFormulaVal")
    return oof


def choose(q, logit, y, home, profiles):
    cuts = np.arange(-35, 46) / 100.0
    choices = {}
    for w in (0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0):
        z = (1 - w) * q + w * logit / 3.5
        rates = []
        for h in [False, True]:
            pos = np.sort(z[(home == h) & y])
            neg = np.sort(z[(home == h) & ~y])
            tp = len(pos) - np.searchsorted(pos, cuts)
            fp = len(neg) - np.searchsorted(neg, cuts)
            f = 2 * tp / (len(pos) + tp + fp)
            pr = tp / np.maximum(tp + fp, 1)
            rc = tp / len(pos)
            rates.append(0.65 * f + 0.35 * np.minimum(pr, rc))
        for name, b in profiles.items():
            target = (1 - b) * rates[0] + b * rates[1]
            smooth = np.convolve(target, np.ones(7) / 7, "valid")
            j = smooth.argmax()
            if name not in choices or choices[name]["objective"] < smooth[j]:
                cut = cuts[j + 3]
                choices[name] = dict(
                    weight=w,
                    cut=float(cut),
                    objective=float(smooth[j]),
                    valid=report(z[~home], y[~home], cut),
                    cal=report(z[home], y[home], cut),
                )
    return choices


def main():
    dev = ("valid", "cal")
    a = [dict(np.load(p + "_x.npz")) for p in dev]
    label = [dict(np.load(p + "_dev.npz")) for p in dev]
    x, q, paths = [np.concatenate([d[k] for d in a]) for k in ("x", "q", "paths")]
    y, g = [np.concatenate([d[k] for d in label]) for k in ("y", "fold")]
    home = np.arange(len(y)) >= len(label[0]["y"])
    assert all(len(set(g[paths == n])) == 1 for n in set(paths))
    pred = train(x, y, g, home)
    np.save("oof7.npy", pred)
    c = choose(q, pred, y, home, {"balanced": 0.45, "vocal": 0.0, "home_dev": 1.0})
    # The training annotation set has few breaths marked positive. This is a
    # false-alarm constraint only. No claim of validation sensitivity for panting.
    r = a[1]["rescue"]
    control = label[1]["y"]
    # Only newly fired alerts can add false alarms to the V6 baseline.
    negative = (a[1]["q"] < -0.06) & ~control
    grid = np.arange(15, 100, 5) / 100.0
    c["rescue_cut"] = [
        float(next((t for t in grid if not np.any((u >= t) & negative)), 1.01))
        for u in r.T
    ]
    c["recall_cut"] = [
        float(next((t for t in grid if np.sum((u >= t) & negative) <= 3), 1.01))
        for u in r.T
    ]
    guard = np.concatenate([cat_guard(d["p"], d["paths"]) for d in a])
    c["cat_cut"] = float(
        next(
            (
                t
                for t in np.arange(40, 100, 5) / 100
                if not np.any((guard >= t) & (q >= -0.06) & y)
            ),
            1.01,
        )
    )
    c["primary"] = "home"
    c["branches"] = ["breath", "bark", "rough"]
    c["dev_rescues"] = {
        k: {
            "positive": int(
                np.sum(
                    ((d["rescue"] >= c["rescue_cut"]).any(1))
                    & (d["q"] < -0.06)
                    & truth["y"]
                )
            ),
            "negative": int(
                np.sum(
                    ((d["rescue"] >= c["rescue_cut"]).any(1))
                    & (d["q"] < -0.06)
                    & ~truth["y"]
                )
            ),
        }
        for k, d, truth in zip(dev, a, label)
    }
    print("house override", c["rescue_cut"])
    for k in ["balanced", "vocal", "home_dev"]:
        e = c[k]
        print(k, e["weight"], e["cut"], *[round(e[d]["f1"], 4) for d in dev])
    c["sources"] = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in (
            "fit.py",
            "branch.py",
            "build.py",
            "semantic.py",
            "extract.py",
            "score.py",
        )
    }
    c["models"] = {
        n: hashlib.sha256(Path(n).read_bytes()).hexdigest()
        for n in ["probe.npy"] + ["fold%d.cbm" % i for i in range(5)]
    }
    Path("choice.json").write_text(json.dumps(c, indent=2) + "\n")


if __name__ == "__main__":
    main()
