"""Evaluate a follow-up rule. Report earlier benchmarks explicitly as non-blind retests."""

import sys
from datetime import UTC, datetime

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from context import apply, cues, settings
from evaluate import failures, gate, paired, pr_diagnostic, verify
from metrics import report
from synthetic import reference

PARTS = ("test", "fresh", "control")


def generate(key):
    scores = {}
    for k in key:
        a = dict(np.load(R / f"{k}_evidence.npz"))
        names = (
            a.pop("paths")
            if k == "control"
            else np.load(R / f"{k}_scores.npz")["paths"]
        )
        x = cues(a, names)
        raw = {m: apply(x, o["weights"]) for m, o in settings().items()}
        if k != "control":
            v = np.load(R / f"{k}_scores.npz")["expanded"]
            np.testing.assert_allclose(raw["original"], v, atol=1.0e-6, rtol=1.0e-6)
        path = R / f"{k}_second.npz"
        np.savez_compressed(path, paths=names, **raw)
        scores[k] = digest(path)
    return scores


def seal():
    verify()
    scores = generate(PARTS)
    dump(
        R / "second_predictions.json",
        {
            "time": datetime.now(UTC).isoformat(),
            "context": digest(ROOT / "context.json"),
            "scores": scores,
        },
        exclusive=True,
    )


def summary(k, y, z, groups, t=None, old=None, original=None):
    modes = settings()
    preds = {m: z[m] >= o["cut"] for m, o in modes.items()}
    d = {
        "windows": len(y),
        "positive": int(y.sum()),
        "files": len(set(z["paths"])),
        "models": {},
    }
    for m, b in preds.items():
        v = report(z[m], y, modes[m]["cut"])
        v["ranking"] = pr_diagnostic(z[m], y)
        v["rescued"] = int((b & ~preds["original"] & y).sum())
        v["new_false"] = int((b & ~preds["original"] & ~y).sum())
        if t is not None:
            v["errors"] = failures(z, t, b)
        d["models"][m] = v
    if k == "control":
        # Synthetic sources may repeat across mixtures. Do not treat those files
        # as independent real-world recordings for confidence intervals.
        return d
    np.testing.assert_array_equal(
        preds["original"], original["expanded"] >= modes["original"]["cut"]
    )
    d["gates"] = gate(original, y, preds["temporal"], old)
    preds["v5"] = old["v5"].astype(bool)
    preds["v4"] = original["v4"] >= 0
    d["intervals"] = paired(preds, groups, y)
    # A second paired comparison directly against both controls.
    tmp = {"v5": preds["original"], "v4": preds["tuned"], "temporal": preds["temporal"]}
    comp = paired(tmp, groups, y)["temporal"]
    d["vs_original"] = comp["vs_v5"]
    d["vs_tuned"] = comp["vs_v4"]
    return d


def run(check):
    verify()
    sealed = loadjson(R / "second_predictions.json")
    assert sealed["context"] == digest(ROOT / "context.json")
    assert sealed["time"] >= loadjson(ROOT / "context.json")["frozen"]
    results = {}
    for k in PARTS:
        path = R / f"{k}_second.npz"
        assert digest(path) == sealed["scores"][k]
        z = dict(np.load(path))
        if k == "control":
            if check:
                y = np.load(R / "control_y.npy")
            else:
                y = reference(z["paths"])
                np.save(R / "control_y.npy", y)
            results[k] = summary(k, y, z, z["paths"])
            continue
        a = dict(np.load(R / f"{k}_scores.npz"))
        old = dict(np.load(ROOT / "reference" / f"{k}.npz"))
        t = dict(np.load(R / f"{k}_truth.npz"))
        np.testing.assert_array_equal(a["paths"], z["paths"])
        results[k] = summary(k, t["y"], z, a["groups"], t, old, a)
        if k == "fresh":
            keep = ~np.isin(
                a["groups"],
                loadjson(R / "known_overlap.json")["shared_video_ids"]["fresh"],
            )

            def take(data, selector=keep):
                return {n: v[selector] for n, v in data.items()}

            results["excluding_known_overlap"] = summary(
                k, t["y"][keep], take(z), a["groups"][keep], take(t), take(old), take(a)
            )
    for k, s in results.items():
        for m, v in s["models"].items():
            print(
                k,
                m,
                *[
                    round(v[n], 5)
                    for n in (
                        "precision",
                        "recall",
                        "f1",
                        "fp",
                        "fn",
                        "rescued",
                        "new_false",
                    )
                ],
            )
    if check:
        assert loadjson(R / "second_metrics.json") == results
    else:
        dump(R / "second_metrics.json", results, exclusive=True)


if __name__ == "__main__":
    if "--check" in sys.argv:
        run(True)
    else:
        seal()
        run(False)
