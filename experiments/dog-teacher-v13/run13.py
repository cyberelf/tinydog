"""Single-recording execution, with no annotations or cross-recording normalization."""

import numpy as np
import run12 as prior
from cache11 import CACHE
from fit12 import boundaries
from learn13 import RES, M, read

EXPERT = ("s13_", "b13_", "w13_", "a13_", "v13_", "sv13_", "tag13_")


def required(rule):
    if rule["kind"] in ("factor13", "voicegate13"):
        return {k.removeprefix("max/") for k in rule["scene"] + rule["local"]}
    return prior.required(rule)


def resources(names):
    files = prior.resources([k for k in names if not k.startswith(EXPERT)])
    for name in names:
        if name.startswith(EXPERT) and not name.startswith("tag13_"):
            files.add(RES / (name + ".json"))
            files.update(M / h for h in read(name)["heads"])
    return files


def columns(names):
    fields = set()
    for name in names:
        if not name.startswith(EXPERT):
            continue
        if name.startswith("tag13_"):
            fields.add("eat13_scene" if name == "tag13_eat" else "aves13_scene")
        else:
            fields.update(read(name)["cfg"].get("cols", []))
    return fields


def audio(p, fields, assets, device):
    if any(k.startswith("f13_") for k in fields):
        from filtered13 import extract

        extract(p, ["atst"], device, assets)
    if any(k.startswith("eat13_") for k in fields):
        import torch
        from eat13 import Eat, extract
        from eatgrid13 import grid

        base = CACHE / p
        if not all((base / ("eat13." + ext)).is_file() for ext in ("npy", "bin")):
            extract(p, Eat(assets, device), 4)
            if device == "mps":
                torch.mps.empty_cache()
        grid(p)
    if any(k.startswith("aves13_") for k in fields):
        import torch
        from animal13 import Aves, encode, grid

        if not (CACHE / p / "aves13.bin").exists():
            encode(p, Aves(assets, device))
            if device == "mps":
                torch.mps.empty_cache()
        grid(p)


def apply(p, k, device):
    if not k.startswith(EXPERT):
        return prior.apply(p, k, device)
    if k.startswith("tag13_"):
        from probe13 import direct

        return direct(p, k)
    if k.startswith("sv13_"):
        from probe13 import apply as probe

        return probe(p, k)
    if k.startswith("a13_"):
        from adapt13 import apply as adapt

        return adapt(p, k, device)
    from learn13 import apply as tree

    return tree(p, k)


def score(p, rule):
    if rule["kind"] == "factor13":
        from factor13 import infer

        return infer(p, rule)
    if rule["kind"] == "voicegate13":
        from voicegate13 import score as estimate

        return estimate(p, rule)
    return prior.score(p, rule)


def execute(p, rules, assets, v8, device, already=False):
    names = sorted(set().union(*(required(r) for r in rules.values())))
    prior.acoustic(
        p, [k for k in names if not k.startswith(EXPERT)], assets, v8, device, already
    )
    audio(p, columns(names), assets, device)
    for name in names:
        apply(p, name, device)
    result = {k: score(p, r) for k, r in rules.items()}
    for z in result.values():
        if z.shape != boundaries(p)[0].shape or not np.isfinite(z).all():
            raise ValueError("invalid score")
    return result
