"""Execute both actual conditional paths and their counterfactual full-network controls."""

import numpy as np
from audio4 import ROOT, R, digest, dump
from extract import features
from freeze import gate
from legacy import OLD, reference
from network import infer, original
from prep import metadata
from prepare6 import index
from support import FRONT, MODES, PARTS, check_frozen, utc


def run():
    cfg = check_frozen()
    assert not (R / "predictions.json").exists()
    entries = {}
    for k in PARTS:
        x = features(k, "int8")
        d = index(k)
        meta = metadata(k)
        old = reference(k)
        z = {f: d[f] for f in ("paths", "offsets", "groups")}
        z["chunk"] = meta["ix"][:, 0]
        assert set(z["chunk"]) == set(range(len(meta["paths"])))
        assert np.array_equal(meta["ix"][:, 2], d["offsets"])
        for f in (*FRONT, "mel_first"):
            z[f] = gate(k, f)
        for f in OLD:
            z["h2_" + f] = old[f]
        if k != "cal":
            for b in ["v4", "v5"]:
                z[b] = old[b].astype(bool)
        counts = {}
        for mode in MODES:
            y, raw, n, _ = infer(mode, x)
            assert n == len(x)
            net = cfg["networks"][mode]
            base = (y >= net["cutq"]) if "cutq" in net else original(raw, net)
            if k in ["valid", "cal"]:
                with np.load(k + "." + mode + ".npz") as a:
                    assert np.array_equal(raw, a["raw"])
                    if "cutq" not in net:
                        assert np.array_equal(base, a["base"])
            z[mode] = y
            z[mode + "_logits"] = raw
            z[mode + "_base"] = base
            counts[mode] = {"full": n}
            for kind in FRONT:
                keep = z[kind] >= cfg["gates"][kind]["990"]["cut"]
                score, q, calls, _ = infer(mode, x, keep)
                assert np.array_equal(score[keep], y[keep])
                assert np.array_equal(q[keep], raw[keep])
                assert np.all(q[~keep] == -128) and calls == int(keep.sum())
                counts[mode][kind] = calls
            print(k, mode, counts[mode], flush=True)
        p = R / (k + "_scores.npz")
        np.savez_compressed(p, **z)
        entries[k] = {
            "sha256": digest(p),
            "windows": len(x),
            "chunks": len(meta["paths"]),
            "measured_invocations": counts,
        }
    dump(
        R / "predictions.json",
        {
            "selection": digest(ROOT / "selection.json"),
            "sealed_utc": utc(),
            "entries": entries,
        },
        True,
    )


if __name__ == "__main__":
    run()
