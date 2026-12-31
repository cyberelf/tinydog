"""Run frozen research models on acoustic features. No benchmark label access."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from apply11 import predict, read
from audio4 import digest
from cache11 import CACHE, index
from combine11 import primary, run_model
from learning import ROOT, save
from selection11 import gate_score, scene_matrix, score_rule
from soundtags import WEIGHTS
from tables11 import layout

SOURCES = (
    "predict11",
    "apply11",
    "cache11",
    "soundtags",
    "canine",
    "tables11",
    "tracks11",
    "combine11",
    "halfgrid",
    "dense11",
    "sequence11",
    "gate11",
    "selection11",
    "shared11",
    "scene11",
    "learning",
    "baselines",
    "prepare11",
    "encode11",
)


def loadcfg():
    d = read("gate_research")

    def selected(key):
        cfg = d["candidates"][key]["rule"]
        used = [
            (m, w) for m, w in zip(cfg["members"], cfg["weights"], strict=True) if w
        ]
        return dict(
            members=[m for m, _ in used],
            weights=[w for _, w in used],
            scene=cfg["scene"],
            cut=cfg["cut"],
        )

    mix = read("mix_valid")
    return dict(
        primaries=dict(household="room11", vocal="vocal11", single="unified11"),
        selected=d["primary"],
        gated={
            "room11": selected(d["primary"]),
            "soft11": selected("conditional-soft-1.0"),
            "context11": selected("all_context-open-0.0"),
        },
        vocal=dict(members=mix["members"], model=mix["model"]),
        singles={
            "tag11": ["tag_strong", read("tag_strong")["metrics"]["cut"]],
            "unified11": ["unified", read("unified_operating")["shared"]],
            "extra11": ["unified_extra", read("unified_extra_operating")["shared"]],
        },
        legacy_weight=0.5,
    )


def needed(cfg, targets):
    keys = set()
    if "fused11" in targets:
        keys.update(["legacy_joint9"])
    for name, d in cfg["gated"].items():
        if name in targets or name == "room11" and "fused11" in targets:
            keys.update(d["members"])
            if d["scene"]["style"] != "open":
                keys.update(["scene_full_curated", "scene_mobile_curated"])
    if "vocal11" in targets:
        keys.update(cfg["vocal"]["members"])
    for k, (model, _) in cfg["singles"].items():
        if k in targets:
            keys.add(model)
    return sorted(keys)


def names(cfg):
    return [*cfg["gated"], "vocal11", *cfg["singles"], "fused11"]


def signature(cfg):
    checked = set()
    for k in needed(cfg, names(cfg)):
        if k.startswith(("legacy_", "peak_")):
            continue
        if k.startswith("scene_"):
            _, family, mode = k.split("_")
            fname = "scene_" + family
            h = read(fname)[mode]["heads"]
        else:
            fname = k
            h = read(k)["heads"]
        checked.add("results/" + fname + ".json")
        for v in h:
            checked.add("models/" + (v if isinstance(v, str) else v["file"]))
    checked.update(s + ".py" for s in SOURCES)
    checked.update(
        "results/" + p + ".json"
        for p in (
            "gate_research",
            "mix_valid",
            "unified_operating",
            "unified_extra_operating",
        )
    )
    return {s: digest(ROOT / s) for s in sorted(checked)}


def lock():
    f = ROOT / "frozen.json"
    if f.exists():
        raise FileExistsError(f)
    cfg = loadcfg()
    deps = {k: v[1] for k, v in WEIGHTS.items()}
    save(
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            criterion="precision >= 0.95 AND recall >= 0.95 on positive one-second windows at 500 ms hop, any positive-duration overlap",
            rules=cfg,
            hashes=signature(cfg),
            encoders=deps,
        ),
        f,
    )


def locked():
    path = ROOT / "frozen.json"
    obj = json.loads(path.read_text())
    for filename, h in obj["hashes"].items():
        if digest(ROOT / filename) != h:
            raise ValueError("frozen asset mismatch: " + filename)
    return obj["rules"]


def all_scores(part, cfg, targets, v10, device):
    keys = needed(cfg, targets)
    for name in keys:
        predict(part, name, device, v10)
    signals = {
        name: primary(part, name) for name in keys if not name.startswith("scene_")
    }
    g = layout(index(part)["files"])[0]
    out = {}
    for name, d in cfg["gated"].items():
        if name in targets or name == "room11" and "fused11" in targets:
            x = np.column_stack([signals[k] for k in d["members"]])
            q = d["scene"]
            if q["style"] == "open":
                s = np.zeros(g[-1] + 1)
            else:
                s = gate_score(scene_matrix(part), q)
            out[name] = (
                score_rule(x, s, g, d["weights"], q["style"], q["shift"]) - d["cut"]
            )
    if "vocal11" in targets:
        obj = cfg["vocal"]
        out["vocal11"] = run_model(
            np.column_stack([signals[k] for k in obj["members"]]), obj["model"]
        )
    for k, (model, cut) in cfg["singles"].items():
        if k in targets:
            out[k] = signals[model] - cut
    if "fused11" in targets:
        a = cfg["legacy_weight"]
        out["fused11"] = (1 - a) * out["room11"] + a * signals["legacy_joint9"]
    for k in targets:
        if out[k].shape != (len(g),) or not np.isfinite(out[k]).all():
            raise ValueError(k)
    return {key: out[key] for key in targets}


def run(part, cfg, v10, device):
    base = CACHE / part
    out = base / "frozen11.npz"
    if out.exists():
        raise FileExistsError(out)
    scores = all_scores(part, cfg, names(cfg), v10, device)
    ns = index(part)["files"]
    keys = np.array([hashlib.sha256(s[0].encode()).hexdigest() for s in ns])
    np.savez(out, lock=digest(ROOT / "frozen.json"), keys=keys, **scores)
    print("sealed", part, len(ns), digest(out), flush=True)
    return digest(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "predict"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--v10", type=Path, default=ROOT.parent / "dog-teacher-v10")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.action == "freeze":
        lock()
    else:
        cfg = locked()
        items = {k: run(k, cfg, a.v10, a.device) for k in ("fresh", "test")}
        save(
            dict(
                lock=digest(ROOT / "frozen.json"),
                predictions=items,
                created=datetime.now(timezone.utc).isoformat(),
            ),
            ROOT / "results" / "sealed.json",
        )
