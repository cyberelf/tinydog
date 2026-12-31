"""Copy only frozen reference scores from the previous release. No waveforms or labels."""

import sys
from pathlib import Path

import numpy as np
from audio4 import R, digest, dump, loadjson

NAMES = ("v2_context", "v3_context", "standard", "fusion")


def run(base):
    checks = {
        s.split("  ", 1)[1]: s.split("  ", 1)[0]
        for s in (base / "SHA256SUMS").read_text().splitlines()
    }

    def verified(k):
        assert checks[k] == digest(base / k)
        return base / k

    cfg = loadjson(verified("selection.json"))
    old = loadjson(verified("prior/config.json"))
    d = {
        "thresholds": {
            "v4_" + k if k in cfg else k: (cfg[k] if k in cfg else old[k])["threshold"]
            for k in NAMES
        },
        "sources": {},
        "scores": {},
    }
    for part in ("valid", "test", "fresh"):
        path = "results/" + part + "_scores.npz"
        f = verified(path)
        d["sources"][part] = digest(f)
        with np.load(f) as a:
            out = {k: a[k] for k in ("v2_context", "v3_context")}
            for k in ("standard", "fusion"):
                out["v4_" + k] = sum(a[j] * w for j, w in cfg[k]["weights"].items())
            q = verified("prior/scores/" + part + "_scores.npz")
            with np.load(q) as p:
                out["paths"] = p["paths"]
                out["offsets"] = p["offsets"]
                if part != "valid":
                    for key in ("paths", "offsets"):
                        np.testing.assert_array_equal(a[key], p[key])
            dest = R / ("prior_" + part + ".npz")
            np.savez_compressed(dest, **out)
            d["scores"][part] = digest(dest)
    dump(R / "prior.json", d, True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
