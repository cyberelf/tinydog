"""New recording-level classifiers with a fixed temporal branch."""

import argparse
from learning import save, report
from fit12 import boundaries
from cross14 import change
from gated15 import PRESENCE, REFERENCE
from voicegate13 import estimate
from learn13 import truth
from metric20 import VIEWS, RES
from switch18 import styles

GROUPS = {
    "baseline": [],
    "tag": ["tags", "wide", "eff"],
    "content": ["content", "biology", "perch"],
    "speech": ["wav", "yam", "question", "shape"],
    "dual": ["encoder", "question"],
    "central": ["wide", "eff", "question", "content"],
    "all": list(VIEWS),
}


def compare(name, plus=False, switch=False):
    g, st = boundaries("valid")
    y = truth("valid")
    out = {}
    local = REFERENCE + (["b14_wav"] if plus else [])
    ref = None
    for group, items in GROUPS.items():
        scene = PRESENCE + ["v20_" + k for k in items]

        def run(keys):
            bank = {}
            policies = estimate(scene, keys, capture=bank)
            return policies, {k: h.mean(0) for k, h in bank.items()}

        policies, score = run(local)
        if ref is None:
            ref = score["conditional_soft"] >= 0
        if switch:
            alt, alt_score = run(local + ["b18_chain"])
        for key in (
            "conditional_soft",
            "conditional_joint",
            "conditional_guard",
            "full_soft",
        ):
            pred = score[key]
            assert report(y, pred >= 0) == policies[key]["estimate"]["oof"]
            variants = {"direct": pred}
            if switch and key == "conditional_soft":
                possible = styles(pred, alt_score[key], g, st)
                variants.update({k: possible[k] for k in ("confirmed", "extend")})
            for style, z in variants.items():
                q = report(y, z >= 0)
                d = change(y, ref, z >= 0)
                nm = "_".join([group, key, style])
                out[nm] = dict(
                    oof=q,
                    change=d,
                    rule=policies[key]["rule"],
                    alternate=alt[key]["rule"] if style != "direct" else None,
                    style=style,
                )
                if key == "conditional_soft":
                    print(
                        nm,
                        q["tp"],
                        q["fp"],
                        q["fn"],
                        "%.2f %.2f %.2f"
                        % (q["precision"] * 100, q["recall"] * 100, q["f1"] * 100),
                        d["fixed_fp"] + d["fixed_fn"],
                        d["incorrect_fp"] + d["incorrect_fn"],
                        flush=True,
                    )
    save(out, RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--plus", action="store_true")
    ap.add_argument("--switch", action="store_true")
    a = ap.parse_args()
    compare(a.name, a.plus, a.switch)
