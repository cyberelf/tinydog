"""Offline score audit using only NumPy and the packaged predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from metrics import curve, report

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def bootstrap(y, pred, baseline, group):
    names = np.unique(group)
    draws = np.random.default_rng(9401).integers(len(names), size=(4000, len(names)))

    def run(p):
        stats = np.stack(
            [
                np.array([(y[g] & p[g]).sum(), y[g].sum(), p[g].sum()])
                for g in (group == a for a in names)
            ]
        )
        tp, positive, flagged = stats[draws].sum(1).T
        return np.stack([tp / flagged, tp / positive, 2 * tp / (positive + flagged)], 1)

    values = run(pred)

    def interval(x):
        return dict(
            zip(
                ["precision", "recall", "f1"],
                np.quantile(x, [0.025, 0.975], axis=0).T.tolist(),
            )
        )

    return dict(
        ci=interval(values), difference_vs_previous=interval(values - run(baseline))
    )


def group_scores(z, y, threshold, rows, duration):
    hit = z >= threshold
    details = {}
    tag = np.asarray([r["tag"] for r in rows])
    for key, m in [
        ("dog", tag == "dog"),
        ("dog_noise", tag == "dog_noise"),
        ("background", ~y),
        ("1_10", y & (duration <= 10)),
        ("11_25", (duration > 10) & (duration <= 25)),
        ("26_50", (duration > 25) & (duration <= 50)),
        ("51_100", duration > 50),
    ]:
        details[key] = dict(
            n=int(m.sum()), flagged=int(hit[m].sum()), rate=float(hit[m].mean())
        )
    return details


def assess(s, y, threshold):
    v = report(s, y, threshold)
    _, p, r, f = curve(s, y)
    v.update(
        ap=float(p @ np.diff(np.r_[0, r])),
        joint90_possible=bool(np.any((p >= 0.90) & (r >= 0.90))),
        precision_at_90_recall=float(np.max(p[r >= 0.90], initial=0)),
        recall_at_90_precision=float(np.max(r[p >= 0.90], initial=0)),
    )
    return v


def scores(raw, weights):
    return sum(
        (raw[k].max(1) * 0.85 + raw[k].mean(1) * 0.15) * w for k, w in weights.items()
    )


def file_score(d, key, n):
    out = []
    for x in np.split(d[key], d["count"].cumsum()[:-1]):
        out.append(
            max((x[i : i + n].min() for i in range(len(x) - n + 1)), default=-np.inf)
        )
    return np.array(out)


def generate():
    cfg = json.loads((ROOT / "lock.json").read_text())
    baseline = dict(np.load(R / "previous.npz"))
    result = {}
    with (R / "windows.csv").open() as f:
        manifest = list(csv.DictReader(f))
    for split, code in [("train", "5"), ("valid", "6"), ("test", "-1")]:
        raw = dict(np.load(R / ("windows_" + split + ".npz")))
        rr = [r for r in manifest if r["split"] == code]
        y = raw["y"].astype(bool)
        group = np.array([r["group"] for r in rr])
        assert np.array_equal(y, [int(r["dog"]) for r in rr]) and np.array_equal(
            y, raw["duration"] > 0
        )
        res = dict(
            windows=len(y),
            files=len({r["path"] for r in rr}),
            channels=len(set(group)),
            positive=int(y.sum()),
        )
        if split == "test":
            assert np.array_equal(y, baseline["y"]) and np.array_equal(
                group, baseline["names"]
            )
            old = baseline["score"] >= baseline["threshold"]
            res["previous"] = assess(baseline["score"], y, baseline["threshold"])
        for k in ["cnn", "transfer", "transfer_context", "mirror", "single", "context"]:
            z = scores(raw, cfg[k]["weights"])
            t = cfg[k]["threshold"]
            res[k] = assess(z, y, t)
            if split == "valid":
                assert res[k]["tp"] == cfg[k]["tp"] and res[k]["fp"] == cfg[k]["fp"]
            if k in ["single", "context"]:
                res[k]["validation_recall_setting"] = report(z, y, cfg[k]["recall_cut"])
                res[k]["subsets"] = group_scores(z, y, t, rr, raw["duration"])
                alt = res[k]["validation_recall_setting"]
                alt["subsets"] = group_scores(
                    z, y, cfg[k]["recall_cut"], rr, raw["duration"]
                )
                if split == "test":
                    res[k].update(bootstrap(y, z >= t, old, group))
                    alt.update(bootstrap(y, z >= cfg[k]["recall_cut"], old, group))
        if split == "test":
            res["previous"]["subsets"] = group_scores(
                baseline["score"], y, baseline["threshold"], rr, raw["duration"]
            )
        result[split] = res
    for split in ["valid", "test"]:
        alert = dict(np.load(R / ("alert_" + split + ".npz")))
        v = cfg["alert"]
        t = v["threshold"]
        z = file_score(alert, "scores", v["n"])
        y = alert["y"].astype(bool)
        r = report(z, y, t)
        r["n"] = v["n"]
        if split == "test":
            np.testing.assert_array_equal(baseline["paths"], alert["files"])
            np.testing.assert_array_equal(baseline["alert_y"], y)
            np.testing.assert_array_equal(baseline["count"], alert["count"])
            old = file_score(baseline, "alert", 4)
            result["test"]["previous_alert"] = report(old, y, baseline["alert_cut"])
            groups = np.array([Path(p).name.split("+")[0] for p in alert["files"]])
            r.update(bootstrap(y, z >= t, old >= baseline["alert_cut"], groups))
        else:
            assert r["tp"] == v["tp"] and r["fp"] == v["fp"]
        result[split]["alert"] = r
    return result


def render(d):
    for split in ["train", "valid", "test"]:
        for k, m in d[split].items():
            if isinstance(m, dict):
                print(
                    split,
                    k,
                    "P %.3f R %.3f F1 %.3f TP %d FP %d FN %d TN %d"
                    % (
                        m["precision"],
                        m["recall"],
                        m["f1"],
                        m["tp"],
                        m["fp"],
                        m["fn"],
                        m["tn"],
                    ),
                )


if __name__ == "__main__":
    x = generate()
    (R / "metrics.json").write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    render(x)
