"""Audio-level dog presence and distractor models with strong and weak supervision."""

import argparse
import json

import numpy as np
from cache11 import index
from frames import CACHE
from learning import DEV, ROOT, TRAIN, catfit, display, save, stats
from tables11 import compressed, layout


def file_labels(part):
    if part not in TRAIN + DEV:
        raise ValueError(part)
    data = json.loads((CACHE / part / "supervision.json").read_text())
    return np.asarray(
        [
            [
                bool(s["broad"]) or "Dog" in s["weak"],
                bool(s["cat"]) or "Cat" in s["weak"],
            ]
            for s in data
        ],
        bool,
    )


def summarize(local, groups):
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    ends = np.r_[starts[1:], len(groups)]
    n = (ends - starts)[:, None]
    mean = np.add.reduceat(local, starts, axis=0) / n
    pk = np.maximum.reduceat(local, starts, axis=0)
    second = np.stack(
        [
            np.sort(local[a:b], axis=0)[-min(2, b - a)]
            for a, b in zip(starts, ends, strict=True)
        ]
    )
    topk = np.stack(
        [
            np.sort(local[a:b], axis=0)[-min(4, b - a) :].mean(axis=0)
            for a, b in zip(starts, ends, strict=True)
        ]
    )
    var = np.add.reduceat(local * local, starts, axis=0) / n - mean**2
    return np.column_stack([pk, mean, second, topk, np.maximum(var, 0) ** 0.5]).astype(
        "f"
    )


def features(
    files, yam, atst=None, passt=None, mn10=None, mn40=None, cp=None, plus=None
):
    groups, _, _ = layout(files)
    # Animal vocals, human voices, breathing, and common background sounds.
    idx = [*range(0, 21), *range(32, 49), *range(66, 97), 132]
    local = [yam[:, idx]]
    if atst is not None:
        for tags in (atst, passt, (atst + passt) / 2):
            local.extend([tags, compressed(tags)])
    if mn10 is not None:
        mob = (mn10 + mn40) / 2
        local.extend([mob[:, 0], mob[:, 2], mn10[:, 0], mn40[:, 0]])
    if cp is not None:
        local.append(cp)
    if plus is not None:
        local.append(plus)
    return summarize(np.column_stack(local), groups)


def table(part, kind):
    root = CACHE / part
    files = index(part)["files"]
    tags = [np.load(root / "yam.npy")]
    if kind in ("tags", "mobile", "full"):
        tags.extend(np.load(root / (k + ".npy")) for k in ("atst", "passt"))
    if kind in ("mobile", "full"):
        tags.extend(np.load(root / (k + ".npy")) for k in ("mn10", "mn40"))
    if kind == "full":
        from tables11 import cp_features, dense_features, maps

        v = maps(part, ["cp_atst", "cp_passt", "cp_beats"])
        f = cp_features(np.column_stack([z[:, :3] for z in v]).astype("f"))
        tags.append(dense_features(f, files)[:, :24])
    return features(files, *tags)


def predict(x, models):
    return np.mean(
        [m.predict(x, prediction_type="RawFormulaVal", thread_count=3) for m in models],
        axis=0,
    )


def fit(kind):
    x = {p: table(p, kind) for p in ("room", "extra", "weak", "cal")}
    labels = {p: file_labels(p) for p in x}
    info = {}
    for mode, label, train in [
        ("curated", 0, ["room", "extra"]),
        ("expanded", 0, ["room", "extra", "weak"]),
        ("cats", 1, ["room", "extra", "weak"]),
    ]:
        values = np.concatenate([x[p] for p in train])
        y = np.concatenate([labels[p][:, label] for p in train])
        weight = np.concatenate(
            [np.full(len(x[p]), dict(room=1.0, extra=0.45, weak=0.8)[p]) for p in train]
        )
        heads = []
        files = []
        for seed, depth, it in [(1141, 4, 180), (1147, 5, 225), (1151, 6, 240)]:
            clf = catfit(values, y, weight, seed, depth, it, 0.07)
            dest = "scene_" + kind + "_" + mode + "_" + str(seed) + ".cbm"
            clf.save_model(str(ROOT / "models" / dest))
            heads.append(clf)
            files.append(dest)
        d = dict(parts=train, heads=files, results={})
        for part in ["cal"] + (["weak"] if mode == "curated" else []):
            z = predict(x[part], heads)
            scores = stats(z, labels[part][:, label])
            d["results"][part] = scores
            display("scene_" + mode + " " + kind + " " + part, scores)
            np.save(CACHE / part / ("scene_" + kind + "_" + mode + ".npy"), z)
        info[mode] = d
    save(info, ROOT / "results" / ("scene_" + kind + ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kinds", nargs="+", choices=["yam", "tags", "mobile", "full"])
    for k in parser.parse_args().kinds:
        fit(k)
