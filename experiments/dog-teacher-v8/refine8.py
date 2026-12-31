"""Fit paired models on identical windows with the original vs expanded training targets."""

import json, hashlib
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier
from domain8 import from_cache
from metrics import report
from branch import cat_guard
from score import load, predict

ROOT = Path(__file__).resolve().parent
HEADS = {"base8": ("room", "y"), "wide8": ("room", "broad"), "vocal8": ("strong", "y")}
SEEDS = (819, 821, 823)


def fit_head(key, x):
    part, target = HEADS[key]
    labels = np.load(part + "_label8.npz")
    assert np.array_equal(labels["paths"], x[0])
    for i, seed in enumerate(SEEDS):
        head = CatBoostClassifier(
            iterations=270,
            depth=5 + i,
            learning_rate=0.06,
            l2_leaf_reg=5,
            random_seed=seed,
            rsm=0.7,
            thread_count=5,
            verbose=False,
            allow_writing_files=False,
        )
        head.fit(x[1], labels[target].astype(int))
        head.save_model(key + "_" + str(seed) + ".cbm")


def logits(key, x, root="."):
    values = []
    for seed in SEEDS:
        m = CatBoostClassifier().load_model(
            str(Path(root) / (key + "_" + str(seed) + ".cbm"))
        )
        values.append(m.predict(x, prediction_type="RawFormulaVal", thread_count=4))
    return np.mean(values, axis=0) / 3.5


def rules(v, z, style, alpha):
    if style == "linear":
        return (1 - alpha) * v + alpha * z
    if style == "recover":
        return np.maximum(v, z - alpha)
    raise ValueError(style)


def pick(v, z, y):
    grid = np.arange(-45, 71) / 100.0
    best = None
    for style, weights in [
        ("linear", [0, 0.15, 0.30, 0.45, 0.6, 0.75, 0.9, 1]),
        ("recover", [0, 0.15, 0.30, 0.45, 0.6, 0.75, 0.9]),
    ]:
        for w in weights:
            val = rules(v, z, style, w)
            tp = y.sum() - np.searchsorted(np.sort(val[y]), grid)
            fp = (~y).sum() - np.searchsorted(np.sort(val[~y]), grid)
            p = tp / (tp + fp).clip(1)
            r = tp / y.sum()
            f = 2 * tp / (y.sum() + tp + fp)
            obj = np.convolve(
                0.55 * f + 0.45 * np.minimum(p, r), np.ones(9) / 9, "valid"
            )
            j = obj.argmax()
            if best is None or best["objective"] < obj[j]:
                cut = float(grid[j + 4])
                best = dict(
                    style=style,
                    alpha=w,
                    threshold=cut,
                    objective=float(obj[j]),
                    dev=report(val, y, cut),
                )
    return best


def learn():
    for part in ("room", "strong"):
        x = from_cache(part)
        for key, (data, _) in HEADS.items():
            if data == part:
                print("training", key, x[1].shape, flush=True)
                fit_head(key, x)
    cfg = {"primary": "wide8", "modes": {}}
    c, models = load(".")
    for part in ("cal", "valid"):
        n, x = from_cache(part)
        lab = np.load(part + "_label8.npz")
        assert np.array_equal(lab["paths"], n)
        cache = np.load(part + "_x.npz")
        v = predict(
            c, models, cache["x"], cache["q"], cache["rescue"], cat_guard(cache["p"], n)
        )
        y = lab["broad"]
        print(
            part,
            "reference",
            len(y),
            int(y.sum()),
            "V6 F1",
            round(report(v["v6"], y, 0)["f1"], 4),
        )
        for key in HEADS:
            if (part == "valid") != (key == "vocal8"):
                continue
            z = logits(key, x)
            record = pick(v["v6"], z, y)
            record.update(head=key, anchor="v6")
            cfg["modes"][key] = record
            print(
                key,
                record["style"],
                record["alpha"],
                record["threshold"],
                round(record["dev"]["f1"], 4),
            )
            if key == "wide8":
                # Fixed architecture and cut shared with label-ablation control.
                cfg["modes"]["same_rules8"] = {
                    **{k: record[k] for k in ("style", "alpha", "threshold", "anchor")},
                    "head": "base8",
                }
                # Explicit safety net for low-energy and non-bark household sounds.
                cfg["modes"]["hybrid8"] = {
                    "anchor": "wide8",
                    "extra": "recall",
                    "veto": "cat",
                }
    cfg["models"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(Path(".").glob("*8_*.cbm"))
    }
    cfg["sources"] = {
        f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
        for f in [
            "refine8.py",
            "domain8.py",
            "truth8.py",
            "mobile.py",
            "frames8.py",
            "multidata.py",
            "compare_labels.py",
        ]
    }
    cfg["choice7"] = hashlib.sha256(Path("choice.json").read_bytes()).hexdigest()
    Path("choice8.json").write_text(json.dumps(cfg, indent=2) + "\n")


def predict8(c, c8, v, x, rescue, guard, root="."):
    out = dict(v)
    heads = {k: logits(k, x, root) for k in HEADS}
    for k, m in c8["modes"].items():
        if k == "hybrid8":
            extra = (rescue - c["recall_cut"]).max(1)
            out[k] = np.minimum(
                np.maximum(out[m["anchor"]], extra), c["cat_cut"] - guard
            )
        else:
            out[k] = (
                rules(out[m["anchor"]], heads[m["head"]], m["style"], m["alpha"])
                - m["threshold"]
            )
    return out


if __name__ == "__main__":
    learn()
