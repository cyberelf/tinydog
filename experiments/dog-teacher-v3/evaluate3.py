"""One-pass scoring with labels only after the frozen prediction bundle is sealed."""

import csv
import datetime
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import ROOT, R, load, read, rows, write
from download_eval import TARGET
from inference import config, digest
from metrics import curve, report
from predict3 import SETS
from scene import labels, targets, video
from v2_inference import config as baseline


def check():
    log = json.loads((R / "predictions.json").read_text())
    cfg = config()
    assert log["lock_hash"] == digest(ROOT / "selection.json")
    assert log["created_utc"] > cfg["frozen_utc"]
    for k in SETS:
        assert digest(R / (k + "_scores.npz")) == log["scores"][k]
    return cfg


def thresholds(cfg):
    v = baseline()
    out = {"v2_" + k: v[k]["thresholds"]["recall90"] for k in ("context", "single")}
    out.update({"v3_" + k: cfg[k]["threshold"] for k in ("context", "single", "wide")})
    return out


def external(k, data):
    if k == "fresh":
        e = labels("validation/validation.tsv")
    else:
        e = defaultdict(list)
        with tarfile.open(TARGET, "r:gz") as a:
            text = a.extractfile("metadata/eval/public.tsv").read().decode("utf-8-sig")
        for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
            e[Path(r["filename"]).name].append(
                (float(r["onset"]), float(r["offset"]), r["event_label"])
            )
    p = data["paths"]
    missing = set(p) - set(e)
    print(
        k,
        "matched",
        len(set(p) & set(e)),
        "of",
        len(set(p)),
        "files, missing",
        len(missing),
        sorted(missing)[:2],
        flush=True,
    )
    assert not missing
    t = np.stack([targets(e[path], s / 16000) for path, s in zip(p, data["offsets"])])
    return t


def boot(y, pred, g):
    groups, index = np.unique(g, return_inverse=True)
    a = np.stack(
        [
            np.bincount(index, weights=n, minlength=len(groups))
            for n in (y & pred, ~y & pred, y & ~pred)
        ],
        1,
    )
    rng = np.random.default_rng(9351)
    parts = [
        a[rng.integers(len(groups), size=(100, len(groups)))].sum(1) for _ in range(40)
    ]
    tp, fp, fn = np.concatenate(parts).T
    return np.column_stack(
        [
            tp / np.maximum(1, tp + fp),
            tp / np.maximum(1, tp + fn),
            2 * tp / np.maximum(1, 2 * tp + fp + fn),
        ]
    )


def interval(values):
    return dict(
        zip(
            ["precision", "recall", "f1"],
            np.quantile(values, [0.025, 0.975], axis=0).T.tolist(),
        )
    )


def tabulate(k, d, labels3, groups, cutoffs):
    tags = labels3.astype(bool)
    y = tags[:, 0]
    available = tags.shape[1] == 3
    n = len(y)
    result = {
        "files": len(set(d["paths"])),
        "groups": len(set(groups)),
        "windows": n,
        "dog": int(y.sum()),
        "negative": int((~y).sum()),
        "metrics": {},
    }
    fields = {
        "file": d["paths"],
        "offset": d["offsets"],
        "group": groups,
        "dog": y.astype(int),
    }
    if available:
        fields.update(cat=tags[:, 1].astype(int), speech=tags[:, 2].astype(int))
        spoken = y & tags[:, 2]
        cat = ~y & tags[:, 1]
        result.update(dog_speech=int(spoken.sum()), cat_without_dog=int(cat.sum()))
    samples = {}
    for key, t in cutoffs.items():
        if key not in d:
            continue
        z = d[key]
        pred = z >= t
        m = report(z, y, t)
        _, pr, re, _ = curve(z, y)
        m.update(
            ap=float(pr @ np.diff(np.r_[0, re])),
            fp_per_1000_negatives=1000 * m["fp"] / result["negative"],
            target_met=min(m["precision"], m["recall"]) >= 0.9,
        )
        if available:
            other = y & ~tags[:, 2]
            m.update(
                dog_speech_tp=int((pred & spoken).sum()),
                dog_speech_recall=float(pred[spoken].mean()),
                no_speech_recall=float(pred[other].mean()),
                cat_fp=int((pred & cat).sum()),
                cat_false_positive_rate=float(pred[cat].mean()),
            )
        if not k.startswith("clips_"):
            samples[key] = boot(y, pred, groups)
            m["interval95"] = interval(samples[key])
        fields[key] = z
        fields[key + "_hit"] = pred.astype(int)
        result["metrics"][key] = m
        print(
            k,
            key,
            "P {:.4f} R {:.4f} F1 {:.4f} AP {:.4f} TP {:d} FP {:d} FN {:d}".format(
                m["precision"],
                m["recall"],
                m["f1"],
                m["ap"],
                m["tp"],
                m["fp"],
                m["fn"],
            ),
            (
                "speech {:d}/{:d} cat {:d}/{:d}".format(
                    m["dog_speech_tp"], spoken.sum(), m["cat_fp"], cat.sum()
                )
            )
            if available
            else "",
            flush=True,
        )
        if not k.startswith("fresh") and k != "cal" and key.startswith("v2"):
            prev = json.loads((ROOT / "v2/metrics.json").read_text())[k]["metrics"][
                key + "_recall90"
            ]
            assert all(m[v] == prev[v] for v in ("tp", "fp", "tn", "fn"))
    if samples:
        for mode in ("single", "context", "wide"):
            ref = "v2_" + ("single" if mode == "single" else "context")
            result[mode + "_paired_delta95"] = interval(
                samples["v3_" + mode] - samples[ref]
            )
    with (R / (k + "_windows.csv")).open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(fields.keys())
        c.writerows(zip(*fields.values()))
    return result


def main():
    cfg = check()
    cuts = thresholds(cfg)
    out = {}
    for k in ["fresh", "valid", "test", "desed", "cal", "clips"]:
        d = dict(np.load(R / (k + "_scores.npz")))
        if k in ("fresh", "desed"):
            labels3 = external(k, d).max(2)
            g = np.array([video(p) if k == "fresh" else p[:11] for p in d["paths"]])
        elif k == "cal":
            labels3 = load(k, "tags").max(2)
            g = np.array([video(p) for p in d["paths"]])
        elif k == "clips":
            names = {a["token"]: a["source"].split("/") for a in read("household.csv")}
            refs = [names[p] for p in d["paths"]]
            assert all(r[1] in ("yes", "no") for r in refs)
            for name in ["test", "validation"]:
                ix = np.array([r[0] == name for r in refs])
                y = np.array([r[1] == "yes" for r in refs])
                split = "clips_" + name
                out[split] = tabulate(
                    split,
                    {a: v[ix] for a, v in d.items()},
                    y[ix, None],
                    d["paths"][ix],
                    cuts,
                )
            continue
        else:
            records = rows(k)
            assert list(d["paths"]) == [r["path"] for r in records]
            labels3 = np.array([int(r["dog"]) for r in records])[:, None]
            g = np.array([r["group"] for r in records])
        out[k] = tabulate(k, d, labels3, g, cuts)
    write("metrics.json", out)
    write(
        "graded.json",
        {
            "time_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "predictions": digest(R / "predictions.json"),
            "metrics": digest(R / "metrics.json"),
        },
    )


if __name__ == "__main__":
    main()
