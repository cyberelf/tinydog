"""Keep the event and window denominators separate. One matched pair at most per event."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from targets import wins


def match(ref, pred, limit):
    if not ref or not pred:
        return 0
    a, b = np.array(ref).T
    c, d = np.array(pred).T
    inter = np.maximum(0, np.minimum(b[:, None], d) - np.maximum(a[:, None], c))
    ok = inter + 1.0e-9 >= limit * ((b - a)[:, None] + (d - c) - inter)
    if min(ok.shape) == 1:
        return int(ok.any())
    return int(ok[linear_sum_assignment(-ok.astype("i"))].sum())


def counts(y, z):
    return [int((y & z).sum()), int(z.sum()), int(y.sum())]


def summary(a):
    tp, found, positive = [int(x) for x in a]
    p = tp / max(1, found)
    r = tp / max(1, positive)
    return dict(
        tp=tp,
        fp=found - tp,
        fn=positive - tp,
        precision=p,
        recall=r,
        f1=2 * tp / max(1, found + positive),
        both95=min(p, r) >= 0.95,
    )


def per_clip(n, ref, pred, window_pred=None, window_true=None):
    y = wins(ref, n) if window_true is None else window_true
    z = wins(pred, n) if window_pred is None else window_pred
    if not len(y) or len(z) != len(y):
        raise ValueError("inconsistent grid")
    w = counts(y, z)
    return [
        *w,
        match(ref, pred, 0.3),
        len(pred),
        len(ref),
        match(ref, pred, 0.5),
        len(pred),
        len(ref),
        int(bool(w[0])),
        int(bool(w[2])),
        int(not ref and bool(pred)),
        int(not ref) * len(pred),
        len(y),
    ]


def aggregate(rows):
    s = np.sum(rows, axis=0).astype("int64").tolist()
    return dict(
        windows=summary(s[:3]),
        events30=summary(s[3:6]),
        events50=summary(s[6:9]),
        files=len(rows),
        positive_files=s[10],
        files_with_positive_hit=s[9],
        files_missed=s[10] - s[9],
        negative_files_with_alert=s[11],
        alerts_in_negative_files=s[12],
        n_windows=s[13],
    )
