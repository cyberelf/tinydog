"""Retrospective ranking diagnostic only. Never persist a test-tuned operating threshold."""

import numpy as np
from pathlib import Path
import json
from audio4 import R
from metrics import curve

out = {}
for part in ["fresh", "test"]:
    results = {}
    for key, v in np.load(part + "_pred.npz").items():
        if key == "paths":
            continue
        y = np.load(R / (part + "_truth.npz"))["y"].astype(bool)
        _, p, r, f = curve(v, y)
        results[key] = dict(
            best_min=float(np.max(np.minimum(p, r))),
            recall_at_p95=float(np.max(r[p >= 0.95], initial=0)),
            precision_at_r95=float(np.max(p[r >= 0.95], initial=0)),
        )
    out[part] = results
(Path(__file__).parent / "results" / "ranking_only.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
