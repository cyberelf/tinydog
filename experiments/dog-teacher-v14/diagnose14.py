"""Use only out-of-fold predictions. Separate edge errors from entire missed/false clips."""

from pathlib import Path

import numpy as np
from aggregate14 import FILE, TIME, evaluate, fold_data
from clean14 import usable
from error14 import gaps
from fit12 import boundaries, load
from learn13 import refs, truth
from learning import report, save
from voicegate13 import COMPACT, LEAN, SCENE, estimate

from domain14 import RES


def baseline(p):
    bank = {}
    if p == "cal":
        info = evaluate(FILE, TIME, fold_data(), capture=bank)
        key = "near_bounded"
        z = bank[key][0]
        q = info[key]["cal"]
    elif p == "valid":
        info = estimate(
            SCENE + ["max/" + k for k in COMPACT], LEAN + ["b14_shape"], capture=bank
        )
        key = "conditional_soft"
        z = bank[key].mean(0)
        q = info[key]["estimate"]["oof"]
    else:
        raise ValueError("development only")
    g, _ = boundaries(p)
    keep = usable(p)[g]
    assert report(truth(p)[keep], z[keep] >= 0) == q
    return z, q


def analyze(p):
    z, measure = baseline(p)
    y = truth(p)
    rec = refs(p)
    g, st = boundaries(p)
    keep = np.isfinite(z)
    ov, gap = gaps(rec, g, st)
    assert np.array_equal(ov > 0, y)
    pred = z >= 0
    hit = pred & y
    present = np.maximum.reduceat(y, st)
    flagged = np.maximum.reduceat(pred, st)
    missed = ~np.maximum.reduceat(hit, st)
    fp = keep & ~y & pred
    fn = keep & y & ~pred
    whole_fp = fp & ~present[g]
    lost = fn & missed[g]
    kind = {}
    for k, q in [
        ("no_label_fp", whole_fp),
        ("no_alert_fn", fn & ~flagged[g]),
        ("no_match_fn", lost),
        ("edge_fp", fp & (gap <= 0.5)),
        ("far_fp", fp & (gap > 0.5) & np.isfinite(gap)),
        ("edge_fn", fn & (ov <= 0.15)),
        ("short_fn", fn & (ov <= 0.35)),
        ("long_fn", fn & (ov > 0.35)),
        ("edge_fn_in_detected", fn & ~missed[g] & (ov <= 0.35)),
        ("long_fn_in_detected", fn & ~missed[g] & (ov > 0.35)),
        ("confident_fp", fp & (z >= 2.0)),
        ("confident_fn", fn & (z < -2.0)),
    ]:
        kind[k] = [int(q.sum()), len(np.unique(g[q]))]
    files = report(present[keep[st]], flagged[keep[st]])
    print(p, measure, "file", files, flush=True)
    print(kind, flush=True)
    # Private, label-blind audio screening for supplementary listening.
    safe = (
        (load(p, "yam")[:, 132] < 0.009)
        & (load(p, "yam")[:, 27:34].max(1) < 0.055)
        & (load(p, "atst")[:, 18] < -3.4)
        & (load(p, "passt")[:, 18] < -3.4)
    )
    avail = np.minimum.reduceat(safe, st)
    err = np.add.reduceat((fp | fn).astype(int), st)
    take = [int(i) for i in np.argsort(-err) if err[i] > 0 and avail[i]]
    print(
        p,
        "listen",
        len(take),
        sum(err[take]),
        [(i, int(err[i])) for i in take[:9]],
        flush=True,
    )
    save(take, Path("domain14/" + p + "_listen.json"))
    np.save("domain14/" + p + "_fold.npy", z)
    return dict(
        windows=measure,
        files=files,
        counts_windows_files=kind,
        kept_windows=int(keep.sum()),
        kept_files=int(keep[st].sum()),
    )


if __name__ == "__main__":
    save({p: analyze(p) for p in ("cal", "valid")}, RES / "baseline_errors14.json")
