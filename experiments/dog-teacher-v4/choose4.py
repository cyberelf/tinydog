"""Validation-only selection with an explicit independent mode and a frozen optional legacy ensemble."""

import sys
from datetime import UTC, datetime

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from metrics import choose, curve, report
from prep import metadata
from targets import refs

ENC = ("atst", "passt")
KINDS = ("plain", "multi", "target", "bark", "home", "offset")
JOINT = ["joint_bark", "joint_multi", "joint_target"]
NAMES = [a + "_" + b for a in ENC for b in KINDS] + JOINT
OLD = ("v2_context", "v3_context", "v3_wide")


def combine(cfg, scores):
    return sum(scores[k] * w for k, w in cfg["weights"].items())


def frozen(part):
    ref = ROOT / "prior/scores"
    p = ref / (part + "_scores.npz")
    assert digest(p) == loadjson(ref / "archive_hashes.json")[part]
    d = metadata(part)
    with np.load(p) as raw:
        np.testing.assert_array_equal(d["paths"][d["ix"][:, 0]], raw["paths"])
        np.testing.assert_array_equal(d["ix"][:, 2], raw["offsets"])
        return {k: raw[k] for k in OLD}


def assess(z, y, d):
    m = choose(z, y)
    t = m["threshold"]
    pos = (d <= 0.1) & y
    m["short"] = float((z[pos] >= t).mean())
    m["to_half"] = float((z[(d <= 0.5) & y] >= t).mean())
    v = []
    for delta in (-0.04, -0.02, 0.02, 0.04):
        q = report(z, y, t + delta)
        v.append(min(q["precision"], q["recall"]))
    m["stable"] = float(np.mean(v))
    m["rank"] = (
        0.43 * m["balanced"]
        + 0.27 * m["stable"]
        + 0.15 * m["ap"]
        + 0.10 * m["f1"]
        + 0.05 * m["to_half"]
    )
    return m


def special(z, y):
    cuts, p, r, _f = curve(z, y)
    ans = {}
    for label, a, b in [("precision95", p, r), ("recall95", r, p)]:
        pos = np.flatnonzero(a >= 0.95)
        if len(pos):
            j = pos[np.lexsort((a[pos], b[pos]))[-1]]
            t = (float(cuts[j]) + float(cuts[min(j + 1, len(cuts) - 1)])) * 0.5
            ans[label] = report(z, y, t)
    return ans


def choices():
    scores = {k: np.load(k + "_dev.npy") for k in NAMES}
    scores.update(frozen("valid"))
    scale = {k: float(z.std()) for k, z in scores.items()}
    assert min(scale.values()) > 0.001
    y, d, _ = refs("valid")

    def test(name, blend):
        weights = {k: float(v / scale[k]) for k, v in blend.items()}
        out = {"name": name, "weights": weights, "fractions": blend}
        out["valid"] = assess(combine(out, scores), y, d)
        out["threshold"] = out["valid"]["threshold"]
        return out

    # A finite family of means. Do not optimize a large stacking layer on the small validation set.
    def mean(keys):
        return {k: 1 / len(keys) for k in keys}

    def mix(a, b, t):
        return {
            **{k: v * t for k, v in a.items()},
            **{k: v * (1 - t) for k, v in b.items()},
        }

    options = {k: {k: 1.0} for k in NAMES}
    for subset in (
        *[(v, (v,)) for v in KINDS],
        ("all", KINDS),
        ("aug", ("multi", "target", "bark", "home")),
        ("base", ("plain", "multi")),
        ("edge", ("target", "offset")),
    ):
        name, ks = subset
        for role, enc in (("both", ENC), ("atst", ENC[:1]), ("passt", ENC[1:])):
            options[role + "_" + name] = mean([a + "_" + b for a in enc for b in ks])
    options["joint_average"] = mean(JOINT)
    options["three_bark"] = mean(["atst_bark", "passt_bark", "joint_bark"])
    options["all_multi"] = mean(["atst_multi", "passt_multi", "joint_multi"])
    options["three_all"] = mix(options["both_all"], options["joint_average"], 0.667)
    options["diverse"] = mix(options["atst_all"], options["passt_bark"], 0.5)
    single = [test(n, w) for n, w in options.items()]
    solo = max(single, key=lambda c: c["valid"]["rank"])
    priors = {
        "v2": {"v2_context": 1.0},
        "mix": {"v2_context": 0.65, "v3_wide": 0.35},
        "broad": {"v2_context": 0.4, "v3_context": 0.3, "v3_wide": 0.3},
    }
    hybrid = []
    for a in dict.fromkeys(
        [
            "both_all",
            "both_aug",
            "both_base",
            "atst_all",
            "passt_all",
            "joint_average",
            "three_all",
            "diverse",
            "three_bark",
            "passt_bark",
            solo["name"],
        ]
    ):
        for b, old in priors.items():
            for w in [0.25, 0.4, 0.5, 0.6, 0.75]:
                hybrid.append(test(a + "+" + b + "-" + str(w), mix(options[a], old, w)))
    best = max(hybrid, key=lambda c: c["valid"]["rank"])
    result = {"standard": solo, "fusion": best}
    for obj in result.values():
        obj["extra"] = special(combine(obj, scores), y)
    result["primary"] = max(
        ("fusion", "standard"), key=lambda k: result[k]["valid"]["rank"]
    )
    result["controls"] = {
        k: test(k, v)
        for k, v in options.items()
        if k
        in (
            "both_plain",
            "both_multi",
            "both_target",
            "both_offset",
            "both_aug",
            "both_all",
        )
    }
    result["protocol"] = digest(ROOT / "protocol.json")
    result["files"] = {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("prior", "models", "encoder")
        for p in sorted((ROOT / folder).rglob("*"))
        if p.is_file()
    }
    return result, scores, single, hybrid


def main(lock):
    result, scores, single, hybrid = choices()
    for k in ("standard", "fusion"):
        z = result[k]
        m = z["valid"]
        print(
            k,
            z["name"],
            "P R F1 AP short stable",
            *[
                round(m[j] * 100, 2)
                for j in ("precision", "recall", "f1", "ap", "short", "stable")
            ],
        )
        print(
            "special",
            [
                (q, round(v["precision"] * 100, 2), round(v["recall"] * 100, 2))
                for q, v in z["extra"].items()
            ],
        )
    if lock:
        result["frozen_utc"] = datetime.now(UTC).isoformat()
        dump(ROOT / "selection.json", result, exclusive=True)
        dump(R / "validation_search.json", single + hybrid)
        np.savez_compressed(R / "valid_scores.npz", **scores)
        print("locked", result["primary"], result["frozen_utc"])


if __name__ == "__main__":
    main("--lock" in sys.argv)
