"""Run the immutable, paired holdout using the exported INT8 graphs."""

import json

import numpy as np
from audio_data import CLASSES, ROOT, R, center, feat, read, sample, wave
from baseline import features
from predict import combine, lite, predict


def detect(s, t, y):
    positive = s >= t
    tp, fp, fn, tn = [
        int(np.sum(mask))
        for mask in [positive & y, positive & ~y, ~positive & y, ~positive & ~y]
    ]
    return dict(
        threshold=float(t),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        accuracy=(tp + tn) / len(y),
    )


def classify(z, b, on=None):
    top = np.argsort(-z, axis=1, kind="stable")[:, :2]
    hit = top == b[:, None]
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (b, top[:, 0]), 1)
    diag = np.diag(cm)
    totals = cm.sum(1)
    out = dict(
        n=len(b),
        hits=int(hit[:, 0].sum()),
        hits2=int(hit.sum()),
        top1=float(hit[:, 0].mean()),
        top2=float(hit.sum() / len(b)),
        cm=cm.tolist(),
        balanced=float(np.mean(diag / totals)),
        macro_f1=float(np.mean(2 * diag / (totals + cm.sum(0)))),
    )
    if on is not None:
        out.update(
            detected=int(on.sum()),
            gated1=int((hit[:, 0] & on).sum()),
            gated2=int((hit.any(1) & on).sum()),
            end_to_end=float((hit[:, 0] & on).mean()),
        )
    return out


def intervals(group, reference, current, task):
    # Resample a channel (detection) or dog (breed) as one cluster. Paired resampling.
    groups = np.unique(group)
    draws = np.random.default_rng(557).integers(len(groups), size=(4000, len(groups)))

    def sample_ratio(pair):
        a, d = pair
        counts = np.array([(a[group == g].sum(), d[group == g].sum()) for g in groups])
        num, den = counts[draws].sum(axis=1).T
        return num / den

    def values(arg):
        if task == "breed":
            z, b = arg
            return sample_ratio((z.argmax(1) == b, np.ones(len(b))))
        positive, y = arg
        return sample_ratio((2 * (positive & y), positive.astype(int) + y))

    now = values(current)
    delta = now - values(reference)
    return dict(
        interval=np.quantile(now, [0.025, 0.975]).tolist(),
        delta_vs_nano=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def test_data():
    rows = [
        r
        for name in ["windows.csv", "more_windows.csv"]
        for r in read(name)
        if r["split"] == "-1"
    ]
    data = []
    for tag in ["breed", "detect", "extra"]:
        with np.load(tag + ".npz") as d:
            m = d["fold"] == -1
            data.append(d["x"][m])
    x = np.concatenate(data)
    raw = np.stack([sample(r) for r in rows])
    for i in range(0, len(x), 64):
        np.testing.assert_allclose(feat(raw[i : i + 64]), x[i : i + 64], atol=1.0e-4)
    return rows, x, raw


def fullclips(rows):
    chunks = []
    ind = []
    for i, r in enumerate(rows):
        a = wave(r["path"])
        if len(a) < 16000:
            a = center(a)
        starts = list(range(0, len(a) - 15999, 8000))
        if starts[-1] != len(a) - 16000:
            starts.append(len(a) - 16000)
        for t in starts:
            chunks.append(a[t : t + 16000])
            ind.append(i)
    return np.stack(chunks), np.bincount(ind)


def pool(z, sizes):
    return np.add.reduceat(z, np.r_[0, sizes.cumsum()[:-1]], axis=0) / sizes[:, None]


def nano(x):
    a = np.concatenate([features(x[j : j + 64]) for j in range(0, len(x), 64)])
    return lite((ROOT / "baseline/nano.tflite").read_bytes(), a)


def run():
    rows, x, raw = test_data()
    a = slice(0, 640)
    d = slice(640, 4134)
    e = slice(4134, None)
    b = np.array([int(r["breed"]) for r in rows])
    y = np.array([r["dog"] == "1" for r in rows])[d]
    g = np.array([r["group"] for r in rows])
    assert np.all(b[d] == -1) and len(b[e]) == 540 and len(y) == 3494
    paths = np.array([r["path"] for r in rows[d]])
    groups = np.unique(g[a])
    assert set(g[e]) <= set(groups)
    group_b = np.array([b[a][g[a] == u][0] for u in groups])
    whole, nums = fullclips(rows[a] + rows[e])
    full_x = np.concatenate([feat(whole[i : i + 64]) for i in range(0, len(whole), 64)])
    baseline = json.loads((ROOT / "baseline/metrics.json").read_text())["nano"]
    arr = dict(b=b, group=g, y=y, clip_windows=nums)
    report = dict(
        classes=CLASSES,
        groups=dict(
            breed=len(groups),
            supplement=len(set(g[e])),
            detection=len(set(g[d])),
            files=len(set(paths)),
        ),
        profiles={},
    )
    for profile, filename in [
        ("nano", None),
        ("compact", "compact.json"),
        ("accuracy", "model.json"),
    ]:
        if filename is None:
            spec = baseline
            th = baseline["validation"]["threshold"]
            logits = nano(raw)
            s = logits[:, 0]
            z = logits[:, 1:]
            whole_z = nano(whole)[:, 1:]
            ref_on = s[d] >= th
            ref_z = z
        else:
            spec = json.loads((ROOT / filename).read_text())
            th = spec["threshold"]
            outputs = predict(spec, x)
            s, z = combine(spec, outputs)
            for k, v in outputs.items():
                scale, zero = spec["models"][k]["output"]
                arr[k] = np.rint(v / scale + zero).astype("int8")
            whole_z = combine(spec, predict(spec, full_x, "breed"))[1]
        arr[profile + "_score"] = s
        arr[profile + "_logits"] = z
        direct = classify(z[a], b[a], s[a] >= th)
        det = detect(s[d], th, y)
        if filename is None:
            for k in ["tp", "fp", "fn", "tn"]:
                assert det[k] == baseline["test"][k], det
            assert direct["cm"] == baseline["test"]["cm"], direct
        print(profile, spec["bytes"], det, direct, flush=True)
        grouped = np.stack([z[a][g[a] == u].mean(0) for u in groups])
        stack = pool(whole_z, nums)
        arr[profile + "_full"] = stack
        m = dict(
            bytes=spec["bytes"],
            macs=spec["macs"],
            detection=det,
            breed=direct,
            supplement=classify(z[e], b[e], s[e] >= th),
            by_dog=classify(grouped, group_b),
            whole=classify(stack[:640], b[a]),
            whole_supplement=classify(stack[640:], b[e]),
            f1_ci=intervals(g[d], (ref_on, y), (s[d] >= th, y), "detect"),
            breed_ci=intervals(g[a], (ref_z[a], b[a]), (z[a], b[a]), "breed"),
            supplement_ci=intervals(g[e], (ref_z[e], b[e]), (z[e], b[e]), "breed"),
        )
        if filename:
            prev = np.r_[s[d][0], s[d][:-1]]
            new = paths != np.roll(paths, 1)
            prev[new] = s[d][new]
            m["history"] = detect(0.8 * s[d] + 0.2 * prev, spec["history_threshold"], y)
            m["alternate"] = {
                k: detect(s[d], v, y) for k, v in spec["alternate"].items()
            }
        report["profiles"][profile] = m
    (R / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(R / "predictions.npz", **arr)


if __name__ == "__main__":
    run()
