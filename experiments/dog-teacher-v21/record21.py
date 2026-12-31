"""Export held-out changes for direct and two-step temporal predictions."""

from compare21 import RES, policy, single, styles, boundaries
from record16 import Record

if __name__ == "__main__":
    out = Record(RES.parent)
    for p, tag, prefix in (("valid", "voice21", "b21_"), ("cal", "home21", "w21_")):
        for suffix in ("full1", "full2", "full1_or", "full1_mid", "near1", "near2"):
            k = prefix + suffix
            out.put(p, k + "_single", single(p, k), [tag, "results", k, "single"])
            out.put(p, k, policy(p, [k])[0], [tag, "results", k, "oof"])
            if p == "valid":
                scene = ["v20_" + h for h in ["wav", "yam", "question", "shape"]]
                a = policy(p, [k], scene)[0]
                b = policy(p, [k, "b18_chain"], scene)[0]
                out.put(
                    p,
                    k + "_metric",
                    styles(a, b, *boundaries(p))["confirmed"],
                    ["metric21", "results", k, "oof"],
                )
    out.finish()
