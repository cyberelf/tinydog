"""Group calibration using only dev-channel scores. Compare local vs scene evidence."""

import argparse

from learning import save
from voicegate13 import COMPACT, LEAN, SCENE, estimate

from domain14 import RES


def compare(name, extra):
    choices = {}
    for kind, members in (("v13", []), ("extra", extra), *((k, [k]) for k in extra)):
        keys = list(dict.fromkeys(LEAN + members))
        variants = estimate(SCENE + ["max/" + k for k in COMPACT], keys)
        choices.update({kind + "_" + k: v for k, v in variants.items()})
        k = max(variants, key=lambda x: variants[x]["value"])
        q = variants[k]["estimate"]["oof"]
        print(
            kind,
            k,
            q["tp"],
            q["fp"],
            q["fn"],
            *[round(100 * q[v], 3) for v in ("precision", "recall", "f1")],
            flush=True,
        )
    order = sorted(choices, key=lambda k: -choices[k]["value"])
    keep = [
        k for k in order if choices[k]["value"] >= choices[order[0]]["value"] - 0.00055
    ]
    winner = min(keep, key=lambda k: len(choices[k]["rule"]["local"]))
    print(winner, choices[winner]["estimate"]["oof"], flush=True)
    save(dict(primary=winner, options=choices, order=order), RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("extras", nargs="+")
    a = ap.parse_args()
    compare(a.name, a.extras)
