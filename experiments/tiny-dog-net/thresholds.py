"""Secondary, exploratory operating points tuned on Barkopedia validation only."""

import json

import numpy as np
from common import MODELS, RESULTS, load, score
from export import run

name = json.loads((RESULTS / "selection.json").read_text())["chosen"]
model = (MODELS / (name + ".tflite")).read_bytes()
d = load(7)
v = d["val"]
t = d["test"][d["b"][d["test"]] < 0]
a = run(model, d["x"][v])[0]
b = run(model, d["x"][t])[0]
possible = [score(a, d["b"][v], d["y"][v], float(h)) for h in np.arange(-4, 5.01, 0.05)]
result = {}
for key in ["precision", "recall"]:
    options = [s for s in possible if s[key] >= 0.90]
    if options:
        best = max(options, key=lambda r: r["f1"])
        result[key] = dict(
            validation=best, test=score(b, d["b"][t], d["y"][t], best["threshold"])
        )
print(result)
(RESULTS / "thresholds.json").write_text(json.dumps(result, indent=2) + "\n")
