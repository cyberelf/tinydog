from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CANDIDATES = ["nano", "micro", "micro_kd", "tiny", "tiny_kd"]


# (type, kernel, stride, output). Stride 2 uses VALID. The final
# time-only mean retains the pitch information in three frequency bins.
def specs(name):
    name = name.split("_")[0]
    if name == "wide":
        return [("c", 3, 2, 16), ("c", 3, 2, 24), ("c", 3, 2, 48), ("c", 3, 1, 48)]
    if name == "teacher":
        return [
            ("c", 3, s, c)
            for s, c in [(2, 24), (1, 24), (2, 48), (1, 48), (2, 80), (1, 96), (1, 96)]
        ]
    if name == "pico":
        return [("c", 3, 2, 4), ("c", 3, 2, 8), ("c", 3, 2, 8)]
    if name == "nano":
        return [("c", 3, 2, 8), ("c", 3, 2, 12), ("c", 3, 2, 16)]
    if name == "micro":
        return [
            ("c", 3, 2, 12),
            ("c", 3, 2, 24),
            ("d", 3, 2, 24),
            ("c", 1, 1, 32),
            ("d", 3, 1, 32),
            ("c", 1, 1, 40),
        ]
    assert name == "tiny"
    widths = [16, 24, 32, 48, 56]
    seq = [("c", 3, 2, widths[0])]
    for i, s in enumerate([2, 1, 2, 1]):
        seq.extend([("d", 3, s, widths[i]), ("c", 1, 1, widths[i + 1])])
    return seq


def load(fold=0):
    d = dict(np.load("data.npz"))
    f = d["fold"]
    d["train"] = np.where((f >= 0) & (f != fold) & (f <= 5))[0]
    d["val"] = np.where((f == fold) | (f == 6))[0]
    d["test"] = np.where(f < 0)[0]
    for a, b in [("train", "val"), ("val", "test"), ("train", "test")]:
        assert not set(d["group"][d[a]]) & set(d["group"][d[b]])
    return d


def score(logits, b, y, threshold=None):
    bb = b >= 0
    det = ~bb
    p = logits[det, 0]
    y = y[det]
    z = logits[bb, 1:]
    b = b[bb]
    if threshold is None:
        th = np.arange(-3, 3.01, 0.05)
        pred = p[:, None] >= th[None, :]
        f = 2 * (pred * y[:, None]).sum(0) / (pred.sum(0) + y.sum())
        threshold = float(th[np.argmax(f)])
    pos = p >= threshold
    tp = int(y[pos].sum())
    fp = int(pos.sum() - tp)
    fn = int(y.sum() - tp)
    tn = len(y) - tp - fp - fn
    if not len(b):
        return dict(
            threshold=threshold,
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
        )
    top = z.argmax(1)
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (b, top), 1)
    return dict(
        threshold=threshold,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        top1=float((top == b).mean()),
        top2=float(
            (np.argsort(-z, axis=1, kind="stable")[:, :2] == b[:, None]).any(1).mean()
        ),
        macro_f1=float(
            (2 * cm.diagonal() / np.maximum(1, cm.sum(1) + cm.sum(0))).mean()
        ),
        balanced=float((cm.diagonal() / np.maximum(1, cm.sum(1))).mean()),
        cm=cm.tolist(),
    )


def quality(s):
    return 0.5 * s["f1"] + 0.25 * s.get("balanced", 0) + 0.25 * s.get("top1", 0)
