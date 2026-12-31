"""Persist ungraded scores before the held-out references are used. Reuse V2 frozen raw scores when available."""

import datetime
import json
import sys

import numpy as np

from data import ROOT, R, load, rows
from inference import cached, combine, config, digest
from third import paths

SETS = ["valid", "cal", "test", "desed", "clips", "fresh"]


def modes(k):
    return ["single"] if k == "clips" else ["context", "wide", "single"]


def predict(k, cfg):
    p = paths(k)
    keys = {kk for m in modes(k) for kk in cfg[m]["weights"]}
    reference = ["v2_single"] if k == "clips" else ["v2_single", "v2_context"]
    fields = {}
    if k == "cal":
        fields.update(dict(np.load("cal_base.npz")))
    elif k != "fresh":
        prior = ROOT / "v2" / (k + "_raw.npz")
        assert (
            digest(prior)
            == json.loads((ROOT / "v2/prediction_manifest.json").read_text())["sets"][k]
        )
        with np.load(prior) as d:
            assert np.array_equal(d["paths"], p)
            for name in reference:
                fields[name] = d[name]
    fields.update(cached(k, sorted((keys | set(reference)) - fields.keys())))
    ts = (
        np.array([int(r["offset"]) for r in rows(k)])
        if k in ("valid", "test")
        else load(k, "offset")
    )
    assert np.all((p[1:] != p[:-1]) | (np.diff(ts) == 8000))
    out = {"paths": p, "offsets": ts, **{r: fields[r] for r in reference}}
    for mode in modes(k):
        z = combine(cfg[mode]["weights"], fields)
        assert len(z) == len(p) and np.isfinite(z).all()
        out["v3_" + mode] = z
        if k in ("cal", "valid"):
            y = load(k, "time").max(1) if k == "valid" else load(k, "tags")[:, 0].max(1)
            from metrics import report

            r = report(z, y, cfg[mode]["threshold"])
            for key in ["tp", "fp", "fn", "tn"]:
                assert r[key] == cfg[mode][k][key], (
                    k,
                    mode,
                    key,
                    r[key],
                    cfg[mode][k][key],
                )
    with (R / (k + "_scores.npz")).open("xb") as f:
        np.savez_compressed(f, **out)
    print("saved", k, len(p), datetime.datetime.now().isoformat(), flush=True)


def seal():
    info = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "lock_hash": digest(ROOT / "selection.json"),
        "scores": {k: digest(R / (k + "_scores.npz")) for k in SETS},
    }
    with (R / "predictions.json").open("x") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    cfg = config()
    for key in sys.argv[1:] or SETS:
        predict(key, cfg)
    if not sys.argv[1:] or "fresh" in sys.argv[1:]:
        seal()
