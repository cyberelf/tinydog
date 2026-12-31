"""Reproduce decision deltas without publishing any recording or file names."""

from assets18 import RES
from fit12 import boundaries
from record16 import Record
from switch18 import get, styles

if __name__ == "__main__":
    out = Record(RES.parent)
    for p, tag, prefix in (("valid", "voice", "b18_"), ("cal", "home", "w18_")):
        ref = get(p, [])[1]
        for group, keys in [
            ("repeated", ["rpt", "match", "chain"]),
            ("mobile", ["eff", "mobile", "paired", "inside"]),
        ]:
            for key in keys:
                k = prefix + key
                z = get(p, [k])[1]
                path = [group + tag + "18", k, "record"] + (
                    ["estimate", "oof"] if p == "valid" else ["cal"]
                )
                out.put(p, k, z, path)
                if key == "chain":
                    q = styles(ref, z, *boundaries(p))
                    for style in ("confirmed", "extend"):
                        out.put(
                            p,
                            style,
                            q[style],
                            ["switch" + tag + "18", "results", style, "oof"],
                        )
    out.finish()
