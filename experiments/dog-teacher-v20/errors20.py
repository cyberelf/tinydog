"""Count errors that no time-boundary-only adjustment can directly repair."""

import json
import numpy as np
from fit12 import boundaries
from learn13 import refs, truth
from error14 import gaps
from paired16 import rows
from learning import report, save
from metric20 import RES
from combine11 import groups


def summarize(y, pred, g, st, overlap, distance):
    anyhit = np.maximum.reduceat(pred, st)
    present = np.maximum.reduceat(y, st)
    fp = pred & ~y
    fn = y & ~pred
    masks = dict(
        empty=fp & ~present[g],
        near=fp & (distance <= 0.5),
        far=fp & present[g] & (distance > 0.5),
        missed=fn & ~anyhit[g],
        short=fn & anyhit[g] & (overlap <= 0.35),
        long=fn & anyhit[g] & (overlap > 0.35),
    )
    if not np.array_equal(np.stack(list(masks.values())).sum(0), fp | fn):
        raise ValueError("errors are not exhaustive")
    chan = groups("valid")
    counts = {
        k: dict(
            windows=int(m.sum()), recordings=len(set(g[m])), channels=len(set(chan[m]))
        )
        for k, m in masks.items()
    }
    return dict(
        windows=report(y, pred), files=report(present, anyhit), partition=counts
    )


if __name__ == "__main__":
    row, prior, _ = rows("valid")
    y = truth("valid")
    assert np.array_equal(row, y)
    g, st = boundaries("valid")
    overlap, distance = gaps(refs("valid"), g, st)
    out = {}
    diffs = json.loads((RES / "paired.json").read_text())["valid"]["changes"]
    for k in ("baseline_conditional_soft_direct", "speech_conditional_soft_confirmed"):
        p = np.array(prior, dtype=bool)
        p[diffs[k]["flip"]] = ~p[diffs[k]["flip"]]
        r = summarize(y, p, g, st, overlap, distance)
        print(
            k,
            r["files"],
            {key: v["windows"] for key, v in r["partition"].items()},
            flush=True,
        )
        out[k] = r
    save(out, RES / "errors20.json")
