"""Fixed modes. The same signatures are used on all evaluation sources."""

import numpy as np
from pathlib import Path
from catboost import CatBoostClassifier
import hashlib, json


def load(directory):
    root = Path(directory)
    c = json.loads((root / "choice.json").read_text())
    for key in c["models"]:
        assert hashlib.sha256((root / key).read_bytes()).hexdigest() == c["models"][key]
    models = [
        CatBoostClassifier().load_model(str(root / ("fold%d.cbm" % i)))
        for i in range(5)
    ]
    return c, models


def predict(c, models, x, q, r, guard):
    logit = np.mean(
        [m.predict(x, prediction_type="RawFormulaVal") for m in models], axis=0
    )
    out = {"v6": q + 0.06}
    for name in ("balanced", "vocal", "home_dev"):
        a = c[name]
        w = a["weight"]
        out[name] = (1 - w) * q + w * logit / 3.5 - a["cut"]
    extra = r - c["rescue_cut"]
    for i, name in enumerate(c["branches"]):
        out[name] = np.maximum(out["v6"], extra[:, i])
    out["home"] = np.maximum(out["v6"], extra.max(1))
    out["combined"] = np.maximum(out["balanced"], extra.max(1))
    out["recall"] = np.maximum(out["v6"], (r - c["recall_cut"]).max(1))
    out["guarded"] = np.minimum(out["home"], c["cat_cut"] - guard)
    return out
