"""Evidence from acoustic content only. Recording IDs never enter the classifier."""

import numpy as np
import torch
from audio4 import M, R
from catboost import CatBoostClassifier
from decoder import aligned_side, restore
from prep import metadata
from trees import tree_features

SPECS = ("atst", "passt", "beats")
MODELS = ["atst_general166", "passt_general166", "atst_special166"]


def load_models():
    return {name: restore(name) for name in MODELS} | {
        k: CatBoostClassifier().load_model(str(M / (k + ".cbm")))
        for k in ["tree", "tree_special"]
    }


def env(v, ix):
    row, slot = ix[:, :2].T
    value = v[row, slot]
    peaks = np.full(len(v), -1e6, "f")
    np.maximum.at(peaks, row, value)
    grid = np.zeros(v.shape, bool)
    grid[row, slot] = True
    left = np.maximum(0, slot - 1)
    right = np.minimum(18, slot + 1)
    lo = np.where(grid[row, left], v[row, left], value)
    hi = np.where(grid[row, right], v[row, right], value)
    return value, peaks[row], np.minimum(lo, hi), np.maximum(lo, hi)


def pooled(t, ix, margin=0.0):
    n = t.shape[1]
    times = (np.arange(n) + 0.5) * 10 / n
    peak = []
    avg = []
    for j in range(19):
        y = t[
            :,
            (times >= j * 0.5 - margin - 1e-8) & (times < j * 0.5 + 1 + margin - 1e-8),
        ]
        peak.append(y.max(1))
        avg.append(y.mean(1))
    r, s = ix[:, :2].T
    return np.stack(peak, 1)[r, s], np.stack(avg, 1)[r, s]


@torch.inference_mode()
def build(legacy, gain, expert, embed, ix, models):
    # Select only output windows assigned to this chunk, including in neighbour features.
    r, _s = ix[:, :2].T
    vals = {}

    def add(label, v, context=True):
        a, b, c, d = env(v, ix)
        vals[label] = a
        if context:
            vals.update({label + "_max": b, label + "_lo": c, label + "_hi": d})

    for v in ("v4", "v5"):
        add(v, legacy[v])
        add(v + "gain", gain[v], False)
    for k, x in legacy.items():
        if k.startswith(("4", "5")):
            add(k, x, False)
    for k, x in embed.items():
        frame = x[:, :, 768:].astype("f")
        for name, p in [
            ("dog", frame[:, :, :4].max(-1)),
            ("other", frame[:, :, 4:8].max(-1)),
            ("cat", frame[:, :, 10:12].max(-1)),
            ("voice", frame[:, :, 12:18].max(-1)),
        ]:
            vals[k + name + "Peak"], vals[k + name + "Mean"] = pooled(p, ix)
    cp = expert["atst"]
    for k in MODELS:
        key = k.split("_")[0]
        cond = torch.from_numpy(aligned_side(cp)) if "special" in k else None
        x = torch.from_numpy(embed[key])
        a, _b, c = models[k](x, cond)
        add(k, a.numpy())
        vals[k + "mean"] = pooled(c[:, :, 0].numpy(), ix)[1]
        vals[k + "cat"] = pooled(c[:, :, 1].numpy(), ix)[0]
        vals[k + "voice"] = pooled(c[:, :, 2].numpy(), ix)[0]
    bank = tree_features(embed["atst"][:, :, 768:], embed["passt"][:, :, 768:], cp)
    for k in ("tree", "tree_special"):
        m = models[k]
        features = bank[:, :, : len(m.feature_names_)].reshape(
            -1, len(m.feature_names_)
        )
        q = m.predict(
            features, prediction_type="RawFormulaVal", thread_count=2
        ).reshape(-1, 19)
        add(k, q.astype("f"))
    for k in SPECS:
        h = expert[k]
        for tag, i in [("dog", 4), ("cat", 2), ("voice", 8)]:
            vals["spec_" + k + tag + "Peak"], vals["spec_" + k + tag + "Mean"] = pooled(
                h[:, :, i], ix
            )
        vals["spec_" + k + "wide"] = pooled(h[:, :, 4], ix, 0.12)[0]
        vals["spec_" + k + "short"] = pooled(h[:, :, 4], ix, -0.12)[0]
        vals["spec_" + k + "clip"] = h[:, :, 4].max(1)[r]
    a = np.stack([vals["spec_" + k + "dogPeak"] for k in SPECS])
    vals["spec_avg"] = a.mean(0)
    vals["spec_std"] = a.std(0)
    clean = [
        "v4",
        "v5",
        "v4gain",
        "v5gain",
        "atst_general166",
        "passt_general166",
        "tree",
    ]
    # Numeric scale conversions fixed across all sets.
    scales = [1.3, 2.0, 1.3, 2.0, 3.25, 3.25, 2.9]
    u = np.stack([vals[k] / sc for k, sc in zip(clean, scales)])
    vals["blend"] = u.clip(-3, 3).mean(0)
    vals["dispersion"] = u.std(0)
    vals["spec_blend"] = (
        0.57 * vals["blend"]
        + 0.18 * vals["spec_avg"] / 1.8
        + 0.15 * vals["atst_special166"] / 3.25
        + 0.10 * vals["tree_special"] / 2.9
    )
    assert all(np.isfinite(z).all() for z in vals.values())
    return vals


def restrict(part):
    from audio4 import ROOT

    if part not in ("valid", "cal") and not (ROOT / "selection.json").is_file():
        raise RuntimeError("selection required")


def cache(part, models):
    restrict(part)
    d = metadata(part)
    x = {
        k: np.load("general_" + k + "_" + part + ".npy", mmap_mode="r")
        for k in ("atst", "passt")
    }
    l, g = [dict(np.load("legacy_" + v + "_" + part + ".npz")) for v in ("raw", "gain")]
    specs = {k: np.load(f"{k}_raw_{part}.npz")[k] for k in SPECS}
    chunks = []
    for i in range(0, len(d["paths"]), 64):
        a = slice(i, i + 64)
        ix = d["ix"]
        ix = ix[(ix[:, 0] >= i) & (ix[:, 0] < i + 64)].copy()
        ix[:, 0] -= i
        chunks.append(
            build(
                *[
                    {k: np.array(v[a]) for k, v in obj.items()}
                    for obj in (l, g, specs, x)
                ],
                ix,
                models,
            )
        )
    stacks = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    np.savez_compressed(R / (part + "_evidence.npz"), **stacks)
    print("acoustic features", part, len(stacks), len(stacks["v4"]), flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(4)
    models = load_models()
    for part in sys.argv[1:]:
        cache(part, models)
