"""Freeze an operating rule on development scores before any test scoring."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from audio4 import ROOT as V6
from audio4 import digest
from cache11 import CACHE, index
from ced11 import SHA as CED
from fit12 import RES, ROOT, read
from flex12 import HASH as FLEX
from learning import save
from predict11 import SOURCES as LEGACY
from run12 import V11, execute, required, resources
from soundtags import WEIGHTS

FROZEN = ROOT / "frozen.json"
SOURCE = (
    "run12",
    "fit12",
    "factor12",
    "devscore12",
    "linear12",
    "unified12",
    "join12",
    "tempo12",
    "representation12",
    "recur12",
    "shift12",
    "flex12",
    "prompts12",
    "isolate12",
    "seal12",
    "infer12",
)
BACKBONES = [
    ("v6", p)
    for p in (
        "encoder/classes.json",
        "encoder/atst.safetensors",
        "encoder/passt.safetensors",
        "weights/atst.safetensors",
        "weights/passt.safetensors",
        "weights/beats.safetensors",
    )
] + [("v8", p) for p in ("eff/mn10.pt", "eff/mn40.pt", "yamnet.h5")]
CODE6 = ("audio4", "backbone", "specialist", "prep")
CODE8 = ("domain8", "mobile", "semantic")
CODE10 = ("frames",)
SPLITS = {"fresh": ("room12", "alt12", "common12"), "test": ("vocal12", "common12")}


def thin(rule):
    d = rule | dict(kind="factor")
    for k, name in [("scene", "file"), ("local", "window")]:
        w = rule[name]
        pairs = [(s, a) for s, a in zip(rule[k], w[1:], strict=True) if a != 0]
        d[k] = [s for s, a in pairs]
        d[name] = [w[0], *[a for s, a in pairs]]
    return d


def select(factor, vote):
    a = read(factor)
    b = read("gate12")
    c = read(vote)
    d = read("unified12")
    primary = thin(a["rules"][a["primary"]]["rule"])
    alt = b["rules"][b["primary"]]["rule"] | dict(kind="gate")
    vocal = c["options"][c["primary"]]["rule"]
    common = d["trials"][d["primary"]]["rule"] | dict(kind="common")
    criteria = {
        k: t["primary"]
        for k, t in [(factor, a), ("gate12", b), (vote, c), ("unified12", d)]
    }
    return dict(room12=primary, alt12=alt, vocal12=vocal, common12=common), criteria


def signatures(rules, choices, roots):
    names = set().union(*(required(r) for r in rules.values()))
    used = resources(names)
    for root, files in [
        (V11, (*LEGACY, "ced11")),
        (ROOT, SOURCE),
        (V6, CODE6),
        (roots["v8"], CODE8),
        (roots["v10"], CODE10),
    ]:
        used.update(root / (k + ".py") for k in files)
    used.update(RES / (k + ".json") for k in choices)
    used.update(roots[k] / f for k, f in BACKBONES)
    names = {}
    for path in sorted(used):
        code = next(k for k, f in roots.items() if path.is_relative_to(f))
        names[code + "/" + str(path.relative_to(roots[code]))] = digest(path)
    return names


def lock(factor, vote, roots):
    if FROZEN.exists():
        raise FileExistsError(FROZEN)
    rules, choice = select(factor, vote)
    sha = signatures(rules, choice, roots)
    assets = {v[0]: v[1] for v in WEIGHTS.values()} | {
        "ced.safetensors": CED,
        "flexsed.pt": FLEX,
    }
    result = dict(
        created=datetime.now(timezone.utc).isoformat(),
        criterion="precision >= 0.95 AND recall >= 0.95, 1 s windows, 0.5 s hop, any positive duration overlap",
        primary=dict(household="room12", vocal="vocal12", single="common12"),
        selection=choice,
        rules=rules,
        scope=SPLITS,
        hashes=sha,
        assets=assets,
    )
    save(result, FROZEN)
    print("frozen", choice, digest(FROZEN), flush=True)


def locked(roots, light=False):
    t = json.loads(FROZEN.read_text())
    for rel, expected in t["hashes"].items():
        name, k = rel.split("/", 1)
        if light and (name, k) in BACKBONES:
            continue
        if digest(roots[name] / k) != expected:
            raise ValueError("frozen content changed: " + rel)
    return t["rules"]


def roots(v8=None, v10=None):
    return dict(
        v6=V6,
        v8=Path(v8 or ROOT.parent / "dog-teacher-v8").resolve(),
        v10=Path(v10 or ROOT.parent / "dog-teacher-v10").resolve(),
        v11=V11,
        v12=ROOT,
    )


def keys(p):
    return np.array(
        [hashlib.sha256(r[0].encode()).hexdigest() for r in index(p)["files"]]
    )


def run(p, cfg, which, assets, v8, device, leaf="frozen12"):
    d = CACHE / p / (leaf + ".npz")
    if d.exists():
        raise FileExistsError(d)
    z = execute(p, {k: cfg[k] for k in which}, assets, v8, device)
    with d.open("xb") as stream:
        np.savez(stream, lock=digest(FROZEN), keys=keys(p), **z)
    print("sealed", p, which, digest(d), flush=True)
    return digest(d)


def seal(args, paths):
    cfg = locked(paths)
    checks = {}
    for p, which in SPLITS.items():
        d = CACHE / p / "frozen12.npz"
        if args.resume and d.exists():
            with np.load(d) as r:
                assert (
                    r["lock"].item() == digest(FROZEN)
                    and np.array_equal(r["keys"], keys(p))
                    and set(r.files) == set(which) | {"lock", "keys"}
                )
                checks[p] = digest(d)
        else:
            checks[p] = run(p, cfg, which, args.assets, paths["v8"], args.device)
    save(
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            lock=digest(FROZEN),
            predictions=checks,
        ),
        RES / "sealed.json",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["freeze", "predict"])
    ap.add_argument("--factor", default="factor12")
    ap.add_argument("--vote", default="voice12")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--v8", type=Path)
    ap.add_argument("--v10", type=Path)
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    a = ap.parse_args()
    torch.set_num_threads(2)
    root = roots(a.v8, a.v10)
    if a.action == "freeze":
        lock(a.factor, a.vote, root)
    else:
        seal(a, root)
