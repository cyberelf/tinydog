"""Combine the V76 voice score or V78 home threshold with a V86 clip veto."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RULE = RES / "rule87.json"
if (ROOT.parent / "dog-teacher-v68").is_dir():
    sys.path[1:1] = [
        str(ROOT.parent / f"dog-teacher-v{i}") for i in (*range(86, 10, -1), 8, 6, 10)
    ]

import numpy as np
import run67
import run68
from cache11 import CACHE
from fit12 import boundaries


def prepare(p, branch, assets, v8, device):
    run68.prepare(p, branch, assets, v8, device)
    if branch == "voice":
        from base55 import RECIPES, infer
        from coarse21 import features

        if not (CACHE / p / "grid21_2.npy").exists():
            features(p, 2)
        for k in RECIPES:
            if not (CACHE / p / ("b55_" + k + ".npy")).exists():
                infer(p, "b55", k)
    elif branch != "home":
        raise ValueError(branch)


def time87(p):
    import chain74
    import islands75
    import lightgbm as lgb
    from grid55 import read

    x, scene, n = read(p, "b55")
    out = {}
    for case in ("independent", "scene"):
        with np.load(chain74.MODELS / ("b74_" + case + ".npz")) as f:
            out[case] = chain74.Model(x, scene, n, case).predict(f["theta"])
    models = [
        lgb.Booster(model_file=str(islands75.MODELS / f"b75_main_regions_{s}.txt"))
        for s in (7501, 7507, 7517)
    ]
    _, b = islands75.votes(x, scene, n, "main", models)
    out["average"] = x.mean(1)
    out["main_prior"] = out["average"] + b
    return out


def verifier(p):
    from data86 import MODELS

    keys = ("scene12", "cedscene12", "eat13_scene", "aves13_scene")
    x = np.column_stack([np.load(CACHE / p / (k + ".npy")).astype("f") for k in keys])
    with np.load(MODELS / "verifier.npz") as f:
        parts = np.split(x, f["tags_split"], axis=1)
        if len(parts) != len(keys):
            raise ValueError("dimensions")
        u = []
        for i, a in enumerate(parts):
            z = ((a - f[f"tags_{i}_mu"]) / f[f"tags_{i}_scale"]).clip(-8, 8)
            u.append(z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-5))
        t = np.column_stack(u) / len(parts) ** 0.5
        w = f["tags_linear"]
    return 3.2 * (t @ w[:-1] + w[-1])


def voice87(z, t, c):
    v = {k: a - c[k] for k, a in t.items()}
    a = 0.35 * (v["scene"] - v["independent"]).clip(-3, 3)
    b = 0.35 * (v["main_prior"] - v["average"]).clip(-3, 3)
    return z + np.where(z >= 0, np.minimum(a, b), np.maximum(a, b))


def home87(z, g, s, cut):
    # Preserve base confidence in accepted files. A veto can never add an alert.
    return np.where((s[g] < cut) & (z >= 0), np.minimum(-1.0e-7, s[g] - cut), z)


def classify(p, branch):
    c = json.loads(RULE.read_text())
    g, st = boundaries(p)
    if branch == "voice":
        z = voice87(run68.classify(p, branch), time87(p), c["voice"])
    elif branch == "home":
        s = verifier(p)
        if s.shape != st.shape or not np.isfinite(s).all():
            raise ValueError("verifier")
        z = home87(
            run67.classify(p, branch) - c["home"]["cut"], g, s, c["home"]["veto"]
        )
    else:
        raise ValueError(branch)
    if z.shape != g.shape or not np.isfinite(z).all():
        raise ValueError("scores")
    return z


def predict(file, branch, device, assets, v8, scratch=None, *, cover_tail=False):
    return run67.predict(
        file,
        branch,
        device,
        assets,
        v8,
        scratch,
        make=prepare,
        score=classify,
        cover_tail=cover_tail,
    )


def cli(compute=predict):
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--branch", choices=["home", "voice"], default="home")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--assets", type=Path, default=run68.ROOT / "assets")
    ap.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    ap.add_argument("--scratch", type=Path)
    ap.add_argument("--cover-tail", action="store_true")
    a = ap.parse_args()
    print(
        json.dumps(
            compute(
                a.file,
                a.branch,
                a.device,
                a.assets,
                a.v8,
                a.scratch,
                cover_tail=a.cover_tail,
            )
        )
    )


if __name__ == "__main__":
    cli()
