"""Recreate the two-stage comparison on held-out channels."""

from ensemble20 import GROUPS, RES, styles
from record16 import Record
from gated15 import REFERENCE, PRESENCE
from voicegate13 import estimate
from fit12 import boundaries

if __name__ == "__main__":
    out = Record(RES.parent)
    g, st = boundaries("valid")
    for k in ["baseline", "speech", "all"]:
        scene = PRESENCE + ["v20_" + v for v in GROUPS[k]]

        def scores(alt):
            bank = {}
            estimate(scene, REFERENCE + alt, capture=bank)
            return bank["conditional_soft"].mean(0)

        base = scores([])
        other = scores(["b18_chain"])
        q = styles(base, other, g, st)
        for name in ["direct", "confirmed", "extend"]:
            flag = k + "_conditional_soft_" + name
            out.put(
                "valid",
                flag,
                base if name == "direct" else q[name],
                ["metricvoice20", flag, "oof"],
            )
    out.finish()
