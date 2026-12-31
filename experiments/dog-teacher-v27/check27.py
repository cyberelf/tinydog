"""Check whether conditioning on the separated tracks survives calibration."""

import argparse
import json

import numpy as np
from assets27 import RES
from compare21 import describe, policy, single
from learn13 import truth
from learning import report, save
from record16 import Record
from record24 import add
from switch18 import styles
from uncertainty19 import run
from views27 import load


def recipes():
    out = {}
    for p, name, pref in [
        ("valid", "voice27", "b27_"),
        ("cal", "limited27", "w27room_"),
        ("cal", "home27", "w27_"),
    ]:
        views = {k: [pref + k] for k in ("raw", "stems", "normal", "full", "addon")}
        views["ref"] = [pref + "ref"] if name == "limited27" else [pref[0] + "24_ref"]
        if name != "limited27":
            for k in ("normal_cat", "full_cat"):
                views[k] = [pref + k]
            views["ref_cat"] = [pref[0] + "19_ref"]
            views["both"] = [pref + "full", pref + "full_cat"]
        out[name] = (p, views)
    return out


def settings(p):
    scene = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    return scene, ["b18_chain"] if scene else []


def parts(p, name, variants, dest=RES):
    q, g, st = load(p)
    scene, bump = settings(p)
    draw = {}
    speech = q[:, 0, 0] >= 0.5
    y = truth(p)
    whole = np.maximum.reduceat(y, st)[g]
    masks = {
        "high_voice": speech,
        "low_voice": ~speech,
        "empty": ~whole,
        "other_in_dog": whole & ~y,
        "dog": y,
    }
    ref = json.loads((dest / (name + ".json")).read_text())["results"]
    for k, ks in {"baseline": [], **variants}.items():
        base = policy(p, ks, scene)[0]
        if bump:
            alt = policy(p, ks + bump, scene)[0]
            base = styles(base, alt, g, st)["confirmed"]
        pred = {"oof": base}
        if len(ks) == 1:
            pred["single"] = single(p, ks[0])
        draw[k] = {}
        for kind, z in pred.items():
            ok = np.isfinite(z)
            if report(y[ok], z[ok] >= 0) != ref[k][kind]:
                raise ValueError("replay")
            r = {}
            for label, m in masks.items():
                f = ok & m
                r[label] = dict(windows=int(f.sum()), **report(y[f], z[f] >= 0))
            draw[k][kind] = r
            print(
                k,
                kind,
                "high voice TP FP FN",
                *[r["high_voice"][s] for s in ("tp", "fp", "fn")],
                "FP on empty",
                r["empty"]["fp"],
                flush=True,
            )
    save(draw, dest / (name + "_voices.json"))


def verify():
    out = Record(RES.parent)
    todo = []
    for name, (p, views) in recipes().items():
        add(out, p, name, views)
        for a, b in [
            ("ref", "full"),
            ("raw", "stems"),
            ("normal", "full"),
            ("normal_cat", "full_cat"),
        ]:
            if b in views:
                todo.append((p, name + "_" + a + "_single", name + "_" + b + "_single"))
        todo.append((p, name + "_baseline", name + "_full"))
    out.finish()
    run(RES.parent, todo, "intervals27")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=[*recipes(), "record"])
    for name in ap.parse_args().names:
        if name == "record":
            verify()
        else:
            p, c = recipes()[name]
            describe(p, name, c, *settings(p), dest=RES)
            parts(p, name, c)
