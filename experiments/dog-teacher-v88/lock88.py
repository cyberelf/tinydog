"""Seal the two historical operating points before joining any references."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from audio79 import screen
from cache11 import CACHE, index
from chain74 import MODELS as M74
from data86 import MODELS as M86
from fit12 import boundaries
from islands75 import MODELS as M75
from lock72 import create, digest, forbid, sha
from model68 import parameters
from run67 import classify as c67
from run67 import rules
from run68 import classify as c68
from run87 import RULE, classify

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOCK = RES / "protocol88.json"
SEALED = RES / "seal88.json"
STORE = Path("local88")
PARTS = {"fresh": ("home", 997, 18724), "test": ("voice", 345, 3494)}
NAMES = {"fresh": ["v67", "v68", "v78", "v87"], "test": ["v67", "v68", "v87"]}


def date():
    return datetime.now(timezone.utc).isoformat()


def source():
    f = {}
    for i in (
        12,
        13,
        14,
        15,
        18,
        20,
        21,
        27,
        28,
        29,
        31,
        33,
        34,
        36,
        39,
        41,
        55,
        67,
        68,
        72,
        74,
        75,
        79,
        86,
        87,
        88,
    ):
        root = next(
            d
            for d in [ROOT.parent / f"v{i}", ROOT.parent / f"dog-teacher-v{i}"]
            if d.is_dir()
        )
        for k in root.glob("*.py"):
            if i == 88 and k.name != "lock88.py":
                continue
            if i == 87 and k.name != "run87.py":
                continue
            f[f"{i}/{k.name}"] = sha(k)
    return digest(f)


def manifest(p):
    folder = screen(p)
    files = index(folder)["files"]
    branch, num, size = PARTS[p]
    if not all(f[0] == "clip.wav" for f in files):
        raise ValueError("name")
    g, st = boundaries(folder)
    if len(st) != num or len(g) != size:
        raise ValueError("coverage")
    root = CACHE / folder
    need = (
        ["w39more_tracks", "scene12", "eat13_scene", "aves13_scene", "cedscene12"]
        if branch == "home"
        else ["b55_scene", "b55_temporal", "b55_contrast"]
    )
    if not all((root / (k + ".npy")).exists() for k in need):
        raise ValueError("heads")
    paths = sorted(root.glob("*.npy"))
    return dict(
        files=len(st),
        windows=len(g),
        manifest=sha(root / "manifest.json"),
        acoustic=digest({m.name: sha(m) for m in paths}),
        arrays=len(paths),
    )


def protocol():
    model = [
        M86 / "verifier.npz",
        M74 / "b74_scene.npz",
        M74 / "b74_independent.npz",
    ] + [M75 / f"b75_main_regions_{s}.txt" for s in (7501, 7507, 7517)]
    return dict(
        comparison="V12 historical repeat, previously examined. No new external set.",
        main="v87",
        control="v12",
        other=NAMES,
        conditions="Two separately configured branches, threshold margin >=0. Report both unchanged populations. Also show the V12 fresh subset without known upstream overlap.",
        target="At least 0.95 precision and at least 0.95 recall in each complete population. Integer checks before rounding.",
        grid="Full 1 second windows at 0.5 second steps, one padded window for shorter files. Positive duration overlap. No extra end window.",
        code=source(),
        assets={f.name: sha(f) for f in model},
        params={b: digest([rules(b), parameters(b)]) for b, _, _ in PARTS.values()},
        rule=json.loads(RULE.read_text()),
        data={p: manifest(p) for p in PARTS},
    )


def verify():
    lock = json.loads(LOCK.read_text())
    if lock["protocol"] != protocol() or lock["id"] != digest(lock["protocol"]):
        raise ValueError("changed inputs")
    return lock["id"]


def freeze():
    form = protocol()
    create(LOCK, dict(id=digest(form), at=date(), protocol=form))
    print("precommitted", digest(form), flush=True)


def calculate():
    code = verify()
    tags = {p: screen(p) for p in PARTS}
    torch.set_num_threads(2)
    sys.addaudithook(forbid)
    STORE.mkdir(exist_ok=True)
    result = {}
    for p, (branch, n, m) in PARTS.items():
        tag = tags[p]
        z = dict(v67=c67(tag, branch), v68=c68(tag, branch))
        if p == "fresh":
            z["v78"] = z["v67"] - json.loads(RULE.read_text())["home"]["cut"]
        z["v87"] = classify(tag, branch)
        if list(z) != NAMES[p] or not all(
            v.shape == (m,) and np.isfinite(v).all() for v in z.values()
        ):
            raise ValueError("decision coverage")
        if branch == "home" and ((z["v87"] >= 0) & (z["v78"] < 0)).any():
            raise ValueError("unsupported addition")
        dest = STORE / (p + ".npz")
        if dest.exists():
            with np.load(dest) as a:
                if a["lock"].item() != code:
                    raise ValueError("foreign lock")
                for k, v in z.items():
                    np.testing.assert_allclose(a[k], v, rtol=0, atol=1e-10)
        else:
            np.savez(dest, lock=code, **z)
        result[p] = dict(
            scores=sha(dest),
            bits={k: digest((a >= 0).astype(int).tolist()) for k, a in z.items()},
        )
        print("sealed", p, n, m, date(), flush=True)
    create(SEALED, dict(id=code, at=date(), predictions=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "predict", "verify"])
    action = parser.parse_args().stage
    {"freeze": freeze, "predict": calculate, "verify": verify}[action]()
