"""Offline verification of hashes, split boundaries, published scores and ESP32 replay."""

import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def data(name):
    return json.loads((R / name).read_text())


def rows(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def check_split():
    rows_all = rows("windows.csv") + rows("more_windows.csv")
    folds = {}
    for r in rows_all:
        assert folds.setdefault(r["group"], r["split"]) == r["split"]
    subset = [r for r in rows_all if r["split"] == "-1"]
    assert len(subset) == 4674
    return subset


def check_counts(positive, y, ref):
    assert positive.shape == y.shape
    tp = (positive & y).sum()
    fp = (positive & ~y).sum()
    fn = (~positive & y).sum()
    tn = (~positive & ~y).sum()
    assert [tp, fp, fn, tn] == [ref[k] for k in ("tp", "fp", "fn", "tn")]
    np.testing.assert_allclose(
        [tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)],
        [ref[k] for k in ("precision", "recall", "f1")],
    )


def check_breed(z, y, ref, gate=None):
    order = np.argsort(-z, axis=1, kind="stable")[:, :2]
    hit = order == y[:, None]
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, order[:, 0]), 1)
    assert (
        cm.tolist() == ref["cm"]
        and hit[:, 0].mean() == ref["top1"]
        and hit.sum() / len(y) == ref["top2"]
    )
    if gate is not None:
        assert (
            int((gate & hit[:, 0]).sum()) == ref["gated1"]
            and int((gate & hit.any(1)).sum()) == ref["gated2"]
        )


def check_trios(z, y, group, gate, ref):
    stats = []
    for dog in np.unique(group):
        ix = np.where(group == dog)[0]
        idx = np.array(list(itertools.combinations(ix, 3)))
        a = np.argsort(-z[idx].sum(1), kind="stable")[:, :2] == y[ix[0]]
        ok = gate[idx].all(1)
        stats.append(
            [
                a[:, 0].mean(),
                a.any(1).mean(),
                ok.mean(),
                (ok & a[:, 0]).mean(),
                (ok & a.any(1)).mean(),
            ]
        )
    np.testing.assert_allclose(
        np.mean(stats, 0),
        [ref[k] for k in ["top1", "top2", "coverage", "gated1", "gated2"]],
    )


def check_esp(key, spec, a, alert, report):
    blob = (ROOT / "firmware" / key / "tiny_dog.bin").read_bytes()
    release = (R / ("qemu-" + key + "-release.txt")).read_text()
    replay = (R / ("qemu-" + key + "-replay.txt")).read_text()
    assert (
        "self-test passed" in release
        and "ready free_internal" in release
        and "replay done" in replay
    )
    assert b"replay done" not in blob and b"alert dog=1" in blob
    nets = list(spec["models"])
    assert len(nets) * 21 == replay.count("window=")
    z = np.zeros((len(a["b"]), 5), dtype="f")
    for i, k in enumerate(nets):
        m = spec["models"][k]
        w = (ROOT / "models" / (k + ".tflite")).read_bytes()
        assert hashlib.sha256(w).hexdigest() == m["sha256"] and w in blob
        assert (ROOT / "esp32/profiles" / key / ("slot%d.tflite" % i)).read_bytes() == w
        scale, zero = m["output"]
        out = (a[k].astype("f") - zero) * scale
        if i == 0:
            assert m["kind"] == "frame"
            score = out.max(1) * 0.75 + out.mean(1) * 0.25
            frames = out
        else:
            assert m["kind"] == "breed"
            z += out * m["weight"]
    np.testing.assert_allclose(a[key + "_logits"], z, atol=1e-6)
    np.testing.assert_allclose(a[key + "_score"], score, atol=1e-6)
    assert sum(m["bytes"] for m in spec["models"].values()) == spec["bytes"]
    records = re.findall(r"window=(\d+) net=(\d+) logits=([-\d,]+)", replay)
    assert len(set((i, j) for i, j, _ in records)) == 21 * len(nets)
    cpp = dict(np.load(R / "cpp_logits.npz"))
    mismatches = []
    z_cpp = np.zeros_like(z)
    for k, m in spec["models"].items():
        err = np.abs(cpp[k].astype(int) - a[k])
        assert err.max() <= 1
        assert (err > 0).sum() == data("cpp_frontend.json")[key]["models"][k][
            "differences"
        ]
        scale, zero = m["output"]
        q = (cpp[k].astype("f") - zero) * scale
        if m["kind"] == "frame":
            v = q.max(1) * 0.75 + q.mean(1) * 0.25
            np.testing.assert_array_equal(
                v >= spec["threshold"], score >= spec["threshold"]
            )
        else:
            z_cpp += q * m["weight"]
    mask = a["b"] >= 0
    np.testing.assert_array_equal(
        np.argsort(-z_cpp[mask], kind="stable")[:, :2],
        np.argsort(-z[mask], kind="stable")[:, :2],
    )
    for i, j, v in records:
        k = nets[int(j)]
        got = np.fromstring(v, dtype=int, sep=",")
        delta = got - a[k][int(i)]
        assert len(got) == 5 and np.max(abs(got - cpp[k][int(i)])) <= 1
        for slot in np.flatnonzero(delta):
            mismatches.append((int(i), int(j), int(slot), int(delta[slot])))
    # The saved compact replay differs at one frame by one quantization level.
    # The portable C++ build reproduces that exact value. No threshold was crossed.
    assert mismatches == ([(2, 0, 3, -1)] if key == "compact" else []), mismatches
    top = np.argsort(-z[:3].sum(0), kind="stable")[:2]
    names = report["classes"]
    assert "trio top1=" + names[top[0]] + " top2=" + names[top[1]] in replay
    stream = re.findall(r"stream tick=(\d+) value=([-.\d]+)", replay)
    assert [int(k) for k, _ in stream] == [0, 12, 25, 37, 50, 62, 75]
    np.testing.assert_allclose(
        [float(x) for _, x in stream], alert[key][:7], atol=2.0e-6
    )
    assert replay.count("alert dog=1") == 1
    lag = re.findall(r"lag500 score=([-.\d]+) dog=(\d)", replay)
    assert len(lag) == 3
    cfg = data("temporal.json")[key]["selected"]
    for i, (v, h) in enumerate(lag, 640):
        left = score[i] if i == 640 else frames[i - 1, 2:].max()
        val = (
            cfg["alpha"] * max(left, frames[i + 1, :3].max())
            + (1 - cfg["alpha"]) * score[i]
        )
        assert abs(val - float(v)) < 1e-5 and int(h) == int(val >= cfg["threshold"])
    print(
        key,
        len(records) * 5,
        "INT8 values, differences vs Python",
        mismatches,
        "stream/alert/trio OK, app bytes",
        len(blob),
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            h, path = line.split("  ", 1)
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
    rows = check_split()
    report = data("metrics.json")
    a = dict(np.load(R / "predictions.npz"))
    b = a["b"]
    y = a["y"]
    g = a["group"]
    d = slice(640, 4134)
    assert [int(r["breed"]) for r in rows] == b.tolist()
    assert [r["group"] for r in rows] == g.tolist()
    assert [int(r["dog"]) for r in rows[d]] == y.tolist()
    assert (
        len(set(g[:640])) == 33
        and len(set(g[d])) == 84
        and set(g[4134:]) <= set(g[:640])
    )
    alert = dict(np.load(R / "alert_eval.npz"))
    assert len(alert["path"]) == 345 and alert["y"].sum() == 227
    assert set(alert["path"]) == set(r["path"] for r in rows[d])
    for key, m in report["profiles"].items():
        gate = a[key + "_score"] >= m["detection"]["threshold"]
        z = a[key + "_logits"]
        check_counts(gate[d], y, m["detection"])
        for tag, tri, idx in [
            ("breed", "original", slice(0, 640)),
            ("supplement", "supplement", slice(4134, None)),
        ]:
            check_breed(z[idx], b[idx], m[tag], gate[idx])
            check_trios(
                z[idx], b[idx], g[idx], gate[idx], data("multiclip.json")[key][tri]
            )
        if key == "nano":
            continue
        spec = json.loads(
            (ROOT / ("model.json" if key == "accuracy" else "compact.json")).read_text()
        )
        check_esp(key, spec, a, alert, report)
        cfg = data("alerts.json")[key]
        n = cfg["n"]
        flags = alert[key] >= cfg["threshold"]
        pos = np.array(
            [
                any(all(seq[i : i + n]) for i in range(len(seq) - n + 1))
                for seq in np.split(flags, np.cumsum(alert["count"])[:-1])
            ]
        )
        check_counts(pos, alert["y"], data("alert_results.json")[key])
    print("Manifests, scores, model hashes and embedded weights OK")


if __name__ == "__main__":
    main()
