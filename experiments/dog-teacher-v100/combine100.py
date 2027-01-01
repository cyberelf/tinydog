"""Complement short-clip opinions with independent window and recording evidence."""

from pathlib import Path
from argparse import ArgumentParser

import numpy as np
from cells25 import layout
from compare96 import VIEWS, center
from eval91 import dev, score
from grade83 import oof
from grade85 import inputs
from grade92 import folds
from learning import save
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TMP = Path("local100")


def load(q, stage):
    if q.part != "valid":
        raise ValueError("development only")
    nv = np.bincount(q.file)
    start = nv.cumsum() - nv
    n = layout(q.part)[1]
    with np.load("local85/changes.npz") as d:
        np.testing.assert_allclose(q.anchor, d["v76"], rtol=0, atol=1e-8)
        z = d["small_all_targeted"]
    with np.load("local96/valid.npz") as d:
        extra = np.mean([d["balanced_" + k] for k in VIEWS], 0)
        scene = center(extra, folds("valid", None), q.label)
    with np.load("local95/valid.npz") as d:
        p = np.mean([d["matched_peak"], d["vocal"]], 0)
        ps = np.mean([d["scene_matched_peak"], d["scene_vocal"]], 0)
    a, _ = oof(inputs(), q.y, q.label, q.file)
    values = {"text": (p, ps), "whisper": a["small_all"], "other": a["af_all"]}
    with np.load("local98/pilot98_valid_held.npz") as d:
        values["time"] = d["b_all_joint"], d["scene_b_all_joint"]
    if stage in ("temporal", "probe", "complete"):
        with np.load("local98/voice98_valid_held.npz") as d:
            values["time"] = d["mean_joint"], d["scene_mean_joint"]
    if stage in ("probe", "complete"):
        k, t = ("b_all", "start97") if stage == "probe" else ("mean", "voice97")
        with np.load(f"local97/{t}_valid_held.npz") as d:
            values["new"] = d[k + "_joint"], d["scene_" + k + "_joint"]
    if any((a.shape != z.shape or b.shape != start.shape) for a, b in values.values()):
        raise ValueError("alignment")
    return z, n, values, scene


def same(x, s):
    return np.sign(x) * np.where(x * s > 0, np.minimum(abs(x), abs(s)), 0.0)


def propose(z, g, n, values, scene):
    counts = np.bincount(g)
    start = counts.cumsum() - counts
    top = np.maximum.reduceat(z, start)[g]
    q = scene[g].clip(-4, 4)
    short = n[g] <= 80000
    out = {}
    low = expit(0.8 - top)

    def variants(name, u, v):
        x = u.clip(-5, 5)
        s = v[g].clip(-4, 4)
        c = same(x, s)
        a = same(c, q)
        b = same(c, np.where(z >= 0, -6, 6))
        # A low-scoring recording can get a second opinion. Timed disagreements
        # in high-scoring files need an adjacent-window check instead.
        ids = np.arange(len(z))
        left = np.maximum(ids - 1, start[g])
        right = np.minimum(ids + 1, start[g] + counts[g] - 1)
        d = (np.sign(x) == np.sign(x[left])) & (np.sign(x) == np.sign(x[right]))
        reliable = d & (np.abs(x) > 1)
        out[name + "_joint"] = z + 0.32 * c
        out[name + "_weak"] = z + 0.45 * low * c
        out[name + "_vote"] = z + 0.55 * a
        out[name + "_no"] = z + 0.48 * np.minimum(a, 0)
        out[name + "_yes"] = z + 0.48 * np.maximum(a, 0)
        out[name + "_low_no"] = z + 0.48 * low * np.minimum(c, 0)
        out[name + "_brief"] = z + 0.46 * a * short
        out[name + "_conflict"] = z + 0.48 * b * (abs(c) > 1) * short
        out[name + "_run"] = z + 0.40 * a * reliable
        out[name + "_smooth"] = z + 0.30 * x * reliable
        out[name + "_trust"] = z + 0.26 * x * (np.abs(a) > 0.75)

    for key, (x, s) in values.items():
        variants(key, x, s)
    choices = [
        ("all", list(values)),
        ("independent", [k for k in values if k != "whisper"]),
        ("both", ["text", "time"]),
        ("speech", ["text", "other"]),
    ]
    if "new" in values:
        choices.append(("teachers", ["new", "time"]))
    for name, keys in choices:
        v = np.stack([values[k][0].clip(-6, 6) for k in keys])
        w = np.stack([values[k][1].clip(-5, 5) for k in keys])
        variants(name, v.mean(0), w.mean(0))
        if len(keys) > 2:
            variants(name + "_median", np.median(v, axis=0), np.median(w, axis=0))
    return out


def run(stage):
    q = next(dev())
    z, n, values, scene = load(q, stage)
    m = {"v76": q.anchor, "v85": z}
    m.update(propose(z, q.file, n, values, scene))
    metrics = {}
    changes = {}
    for k, x in m.items():
        if not np.isfinite(x).all():
            raise ValueError(k)
        state = score(q, x)
        good = q.y == (x >= 0)
        diff = (x >= 0) != (z >= 0)
        changes[k] = dict(
            changes=int(diff.sum()),
            fixed=int(good[diff].sum()),
            new=int((~good[diff]).sum()),
            files=len(np.unique(q.file[diff])),
        )
        metrics[k] = state
        a = state["windows"]
        if k in ("v76", "v85", "independent_vote") or a["fp"] + a["fn"] < 94:
            print(stage, k, a["tp"], a["fp"], a["fn"], state["empty_fp"], flush=True)
    TMP.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    np.savez(TMP / (stage + ".npz"), **m)
    save(metrics, RES / (stage + "_metrics100.json"))
    save(changes, RES / (stage + "_changes100.json"))


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("stage", choices=["initial", "temporal", "probe", "complete"])
    run(ap.parse_args().stage)
