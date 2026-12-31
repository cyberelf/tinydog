"""Evaluate the same clips with and without a raw speech representation."""

import argparse

import numpy as np
from assets29 import RES
from bytype14 import sets
from clean14 import usable
from compare21 import policy, single, styles
from cross14 import change
from fit12 import boundaries, load
from fusion29 import MODES
from learn13 import truth
from learning import report, save
from record16 import Record
from uncertainty19 import run
from views27 import load as separated


def cases():
    out = {}
    for s, v, tag in [("v29", "b29", "voice"), ("s29", "w29", "home")]:
        p = "valid" if s == "v29" else "cal"
        scenes = [s + "_lang" + str(i) for i in range(4)]
        timing = [v + "_lang" + str(i) for i in range(4)]
        a = {f"layer_{3 * (i + 1)}": ([scenes[i]], [timing[i]]) for i in range(4)}
        a.update(files=(scenes, []), windows=([], timing), together=(scenes, timing))
        out[tag + "probes29"] = (p, a)
        for prefix, k in (
            [(v, "voice29")] if p == "valid" else [(v, "home29"), ("w29more", "more29")]
        ):
            keys = {mode: [prefix + "_" + mode] for mode in MODES}
            pool = [k for group in keys.values() for k in group]
            b = {name: ([], ks) for name, ks in keys.items()}
            b.update(all_nets=([], pool), joint=(scenes, pool + timing))
            out[k] = (p, b)
    return out


def summary(p, name, variants, record=None):
    g, st = boundaries(p)
    keep = usable(p)[g]
    y = truth(p)
    voice = separated(p)[0][:, 0, 0] >= 0.5
    native = load(p, "yam")[:, 0] >= 0.5
    speech = {"high": voice, "low": ~voice, "raw_high": native, "raw_low": ~native}
    if p == "cal":
        _, _, tags = sets()
        annotated = tags["voice_overlap"] | tags["voice_other"]
        speech["annotated"] = annotated
    table = {}
    localfile = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    for tag, (scene, keys) in {"baseline": ([], []), **variants}.items():
        meta = {}
        base, meta["primary"] = policy(p, keys, localfile + scene)
        if p == "valid":
            alt, meta["second"] = policy(p, keys + ["b18_chain"], localfile + scene)
            base = styles(base, alt, g, st)["confirmed"]
        if tag == "baseline":
            ref = base
        group = {"oof": base}
        if len(keys) == 1:
            group["single"] = single(p, keys[0])
        res = {}
        for label, z in group.items():
            if not np.array_equal(np.isfinite(z), keep):
                raise ValueError("mask")
            if record is not None:
                record.put(p, f"{name}_{tag}_{label}", z, [name, tag, label, "total"])
                continue

            def metric(ids, z=z):
                mask = ids & keep
                return dict(windows=int(mask.sum()), **report(y[mask], z[mask] >= 0))

            t = report(y[keep], z[keep] >= 0)
            details = {k: metric(u) for k, u in speech.items()}
            if any(
                t[k] != details["high"][k] + details["low"][k]
                for k in ("tp", "fp", "fn")
            ):
                raise ValueError("splits")
            delta = change(y[keep], ref[keep] >= 0, z[keep] >= 0)
            res[label] = {"total": t, "subsets": details, "change": delta}
            keys3 = ["tp", "fp", "fn"]
            print(
                name,
                tag,
                label,
                *[t[k] for k in keys3],
                "P R F",
                *[round(t[k] * 100, 2) for k in ("precision", "recall", "f1")],
                "voice",
                *[details["high"][k] for k in keys3],
                flush=True,
            )
        table[tag] = dict(**res, rules=meta)
    if record is None:
        save(table, RES / (name + ".json"))


def verify():
    out = Record(RES.parent)
    pairs = []
    for name, (p, variants) in cases().items():
        summary(p, name, variants, out)
        if "probes" in name:
            pairs.append((p, name + "_baseline_oof", name + "_together_oof"))
        else:
            for k in ("fusion", "speechweight", "condition"):
                pairs.append((p, name + "_base_single", name + "_" + k + "_single"))
            pairs.append((p, name + "_baseline_oof", name + "_joint_oof"))
    out.finish()
    run(RES.parent, pairs, "intervals29")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=[*cases(), "record"])
    for name in ap.parse_args().names:
        if name == "record":
            verify()
        else:
            p, m = cases()[name]
            summary(p, name, m)
