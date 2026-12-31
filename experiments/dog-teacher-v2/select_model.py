"""Choose mixtures on Barkopedia validation only. No evaluation features or labels are loaded."""

import datetime
import json

import dense
import numpy as np
import train
from beats import BUNDLE
from data import ROOT, R, load, rows, write
from inference import REFERENCE, cached, combine, digest, get_net, raw
from metrics import choose, desc, report


def average(*names):
    return {k: 1 / len(names) for k in names}


def mix(a, b, w):
    return {
        k: (1 - w) * a.get(k, 0.0) + w * b.get(k, 0.0) for k in dict.fromkeys([*a, *b])
    }


def candidates(mode):
    if mode == "single":
        for group in [
            average("soloA"),
            average("soloA", "soloB"),
            average("soloA", "soloB", "beats1"),
            average("soloA", "beats1"),
        ]:
            yield group
            for w in [0.15, 0.3]:
                yield mix(group, average("conv720"), w)
    else:
        focal = average("longA", "longB")
        full = average("longC", "longD")
        all_long = mix(focal, full, 0.5)
        aligned = average("alignA", "beats2")
        fine = average("denseA", "denseB")
        combo = mix(aligned, fine, 0.5)
        for group in [focal, full, all_long]:
            yield group
            for side in (aligned, fine, combo):
                for side_weight in (0.25, 0.45):
                    blend = mix(group, side, side_weight)
                    yield blend
                    yield mix(blend, average("conv720"), 0.1)
        yield fine
        yield combo


def thresholds(z, y, v):
    # Midpoints retain the exact validation decisions and avoid floating-point ties near boundaries.
    cut = v["recall_cut"]
    rlow = z[z < cut]
    main = (float(rlow.max()) + cut) / 2 if len(rlow) else cut
    neg = z[y == 0]
    limit = int(len(neg) * 0.005)
    edge = np.sort(neg)[::-1][limit]
    above = z[z > edge]
    quiet = (
        (float(edge) + float(above.min())) / 2
        if len(above)
        else float(np.nextafter(edge, np.float32(np.inf)))
    )
    assert report(z, y, quiet)["fp"] <= limit
    assert report(z, y, main)["recall"] >= 0.9
    return {"recall90": main, "quiet": quiet}


def score(v):
    return 0.40 * v["balanced"] + 0.35 * v["p_at_r90"] + 0.25 * v["ap"]


def decide(mode, values, y, subsets):
    trials = []
    for weights in candidates(mode):
        weights = {k: w / float(values[k].std()) for k, w in weights.items()}
        z = combine(weights, values)
        v = choose(z, y)
        # Reduce dependence on any one validation channel by leaving channel groups out.
        subs = np.array([score(choose(z[ix], y[ix])) for ix in subsets])
        quality = 0.45 * score(v) + 0.55 * float(subs.mean()) - 0.15 * float(subs.std())
        trial = {
            "weights": weights,
            "thresholds": thresholds(z, y, v),
            "quality": quality,
            "validation": v,
        }
        trials.append(trial)
    best = max(trials, key=lambda t: t["quality"])
    z = combine(best["weights"], values)
    best["at_threshold"] = {op: report(z, y, t) for op, t in best["thresholds"].items()}
    print(
        mode,
        desc(best["validation"]),
        best["weights"],
        best["at_threshold"],
        flush=True,
    )
    write("candidates_" + mode + ".json", trials)
    return best


def main():
    assert not (ROOT / "lock.json").exists(), "Run selection in a clean replica."
    original = json.loads((REFERENCE / "lock.json").read_text())
    for f in REFERENCE.glob("*"):
        if f.name != "lock.json":
            assert digest(f) == original["hashes"][f.name]
    keys = ["beats1", "beats2", "conv720", *train.RUNS, *dense.RUNS]
    values = raw({k: get_net(k) for k in keys}, *cached("valid"))
    y = load("valid", "time").max(1)
    all_results = {k: choose(z, y) for k, z in values.items()}
    for k in [*train.RUNS, *dense.RUNS]:
        learning = json.loads((R / (k + "_learning.json")).read_text())
        best = max(learning, key=lambda t: t["score"])
        assert abs(best["ap"] - all_results[k]["ap"]) < 0.0001, k
        all_results[k]["epoch"] = best["epoch"]
    for key in ("single", "context"):
        ref = original[key]
        z = combine(ref["weights"], values)
        for m in ["tp", "fp", "fn", "tn"]:
            assert report(z, y, ref["threshold"])[m] == ref[m]
    write("validation_components.json", all_results)
    groups = np.array([r["group"] for r in rows("valid")])
    unique = np.unique(groups)
    rng = np.random.default_rng(1103)
    subsets = [
        ~np.isin(groups, g)
        for _ in range(4)
        for g in np.array_split(rng.permutation(unique), 5)
    ]
    lock = {mode: decide(mode, values, y, subsets) for mode in ["single", "context"]}
    lock["reference"] = {
        m: {
            "weights": original[m]["weights"],
            "threshold": original[m]["recall_cut" if m == "context" else "threshold"],
        }
        for m in ("context", "single")
    }
    files = [
        BUNDLE,
        ROOT / "protocol.json",
        *sorted(train.M.glob("*")),
        *sorted(REFERENCE.glob("*")),
    ]
    lock["hashes"] = {str(p.relative_to(ROOT)): digest(p) for p in files}
    lock["created_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    with (ROOT / "lock.json").open("x") as f:
        json.dump(lock, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
