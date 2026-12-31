"""Extra compression baseline. Use the same development folds as the four main designs."""

import json
import sys

from common import load
from export import export
from train import fit

name = sys.argv[1]
for i in range(5):
    d = load(i)
    s = fit(name, d, i)
    model, metrics = export(name, i, d)
    with open(f"{name}{i}.json", "w") as f:
        json.dump(s, f)
    with open(f"validation_{name}{i}.json", "w") as f:
        json.dump(metrics, f)
