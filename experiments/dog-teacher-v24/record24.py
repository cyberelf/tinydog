"""Check the same training pairs both alone and together with the V14/V20 gates."""

from assets24 import RES
from compare21 import boundaries, policy, single, styles
from record16 import Record
from uncertainty19 import run


def add(out, part, name, variants):
    g, st = boundaries(part)
    scene = (
        ["v20_" + k for k in ["wav", "yam", "question", "shape"]]
        if part == "valid"
        else []
    )
    for tag, keys in {"baseline": [], **variants}.items():
        dest = [name, "results", tag]
        k = name + "_" + tag
        if len(keys) == 1:
            out.put(part, k + "_single", single(part, keys[0]), dest + ["single"])
        q = policy(part, keys, scene)[0]
        if scene:
            q2 = policy(part, keys + ["b18_chain"], scene)[0]
            q = styles(q, q2, g, st)["confirmed"]
        out.put(part, k, q, dest + ["oof"])


def record():
    out = Record(RES.parent)
    selected = []
    for p, prefix, s in [("valid", "b", "voice"), ("cal", "w", "home")]:
        base = {
            k: [prefix + "24_" + k] for k in ["ref", "light", "half", "solo", "both"]
        }
        base["mix"] = [prefix + "24_light", prefix + "24_half"]
        base["joint"] = [prefix + "19_review", prefix + "24_both"]
        tree = {k: [prefix + k] for k in ["19_ref", "19_review", "24_cb", "24_cbplay"]}
        tree["fixed_and_mixed"] = [prefix + "19_review", prefix + "24_cbplay"]
        label = "dose" + s + "24"
        label2 = "trees" + s + "24"
        add(out, p, label, base)
        add(out, p, label2, tree)
        selected.extend(
            [
                (p, label + "_ref_single", label + "_light_single"),
                (p, label + "_ref_single", label + "_half_single"),
                (p, label2 + "_19_review_single", label2 + "_24_cbplay_single"),
            ]
        )
    out.finish()
    run(RES.parent, selected, "intervals24")


if __name__ == "__main__":
    record()
