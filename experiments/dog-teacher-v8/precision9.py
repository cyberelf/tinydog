"""Household-only calibration. Learn from five disjoint groups, never from the review sheet."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from catboost import CatBoostClassifier
from domain8 import from_cache
from refine8 import logits, rules
from metrics import report
from branch import vicinity
import json, hashlib

ROOT = Path(__file__).resolve().parent


def evidence(names, q, wide, raw, mobile, atst, passt, p):
    a = vicinity(q, names, 3, -2.5)
    b = vicinity(wide, names, 3, -2.5)
    frame = (atst + passt) / 2
    gat = frame[:, 10:12].max(1)
    can = frame[:, :8].max(1)
    # Three sources of feline evidence and a local override for a second animal.
    cats = mobile[:, :, 9:14].max(2)
    cat1 = vicinity(p[:, 76:81].max(1), names, 3)
    voice = mobile[:, 0, 2]
    guard = (
        np.sort(cat1, axis=0)[-2] + np.sqrt(cats[:, 0] * cats[:, 1]) + expit(gat + 2.0)
    ) / 3
    protect = expit(can - gat - 1) * np.maximum(voice, p[:, 69:76].max(1))
    guard *= 1 - protect
    m = np.column_stack(
        [
            q,
            wide,
            raw,
            q - wide,
            q + wide,
            a.mean(0),
            a.min(0),
            a.max(0),
            b.mean(0),
            b.min(0),
            b.max(0),
            a[2],
            a[4],
            b[2],
            b[4],
            can,
            gat,
            can - gat,
            guard,
            voice,
            cats,
            frame[:, 7],
            mobile[:, 0, 16],
            p[:, 40],
        ]
    )
    return m, guard


def load_inputs(part):
    a = np.load(part + "_x.npz")
    names, x = from_cache(part)
    assert np.array_equal(names, a["paths"])
    q = a["q"] + 0.06
    z = logits("wide8", x)
    cfg = json.loads(Path("choice8.json").read_text())["modes"]["wide8"]
    raw = rules(q, z, cfg["style"], cfg["alpha"]) - cfg["threshold"]
    mob = (np.load(part + "_mn10.npy") + np.load(part + "_mn40.npy")) / 2
    return evidence(
        names,
        q,
        z,
        raw,
        mob,
        np.load(part + "_atst.npy"),
        np.load(part + "_passt.npy"),
        a["p"],
    )


def corrected(m, guard, logit, w, penalty):
    return (1 - w) * m[:, 2] + w * logit / 3.5 - penalty * guard


def train():
    m, guard = load_inputs("cal")
    y = np.load("cal_label8.npz")["broad"]
    groups = np.load("cal_dev.npz")["fold"]
    pred = np.zeros(len(m))
    for id in range(5):
        ix = groups != id
        head = CatBoostClassifier(
            iterations=150,
            depth=4,
            learning_rate=0.055,
            l2_leaf_reg=8,
            random_seed=970 + id,
            thread_count=5,
            verbose=False,
            allow_writing_files=False,
        )
        head.fit(m[ix], y[ix].astype(int))
        head.save_model("guard9_%d.cbm" % id)
        pred[~ix] = head.predict(m[~ix], prediction_type="RawFormulaVal")
    grid = np.arange(-40, 61) / 100
    choices = {}
    for w in (0, 0.15, 0.3, 0.45, 0.6, 0.75, 1.0):
        for penalty in (0, 0.4, 0.8, 1.2, 1.6, 2.0):
            z = corrected(m, guard, pred, w, penalty)
            tp = y.sum() - np.searchsorted(np.sort(z[y]), grid)
            fp = (~y).sum() - np.searchsorted(np.sort(z[~y]), grid)
            p = tp / np.maximum(tp + fp, 1)
            r = tp / y.sum()
            f = 2 * tp / (y.sum() + tp + fp)
            for mode, obj in [
                ("joint9", 0.7 * np.minimum(p, r) + 0.3 * f),
                ("precision9", 0.55 * p + 0.45 * f),
                ("fscore9", f),
            ]:
                s = np.convolve(obj, np.ones(9) / 9, mode="valid")
                j = s.argmax()
                if mode not in choices or choices[mode]["objective"] < s[j]:
                    cut = grid[j + 4]
                    choices[mode] = dict(
                        weight=w,
                        penalty=penalty,
                        threshold=cut,
                        objective=s[j],
                        dev=report(z, y, cut),
                    )
    cfg = {
        "primary": "joint9",
        "modes": choices,
        "models": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path(".").glob("guard9_*.cbm"))
        },
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "choice8": hashlib.sha256(Path("choice8.json").read_bytes()).hexdigest(),
    }
    Path("choice9.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for k, v in choices.items():
        print(k, v["weight"], v["penalty"], v["threshold"], round(v["dev"]["f1"], 4))


def run(c, m, guard, root="."):
    vals = []
    for filename, digest in c["models"].items():
        f = Path(root) / filename
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digest
        vals.append(
            CatBoostClassifier()
            .load_model(str(f))
            .predict(m, prediction_type="RawFormulaVal", thread_count=4)
        )
    return {
        k: corrected(m, guard, np.mean(vals, axis=0), a["weight"], a["penalty"])
        - a["threshold"]
        for k, a in c["modes"].items()
    }


if __name__ == "__main__":
    train()
