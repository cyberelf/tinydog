"""Post hoc error breakdown. This script never learns a threshold or a model."""

import json

import numpy as np
from grade90 import LEGACY, T, load, targets


def breakdown(key, split):
    frozen = load("frozen")["models"][key]
    p = split
    mode = "preset" if key in ("home", "voice") else "common"
    cut = (
        frozen["common"]
        if mode == "common"
        else frozen["cuts"]["cal" if key == "home" else "valid"]
    )
    z = np.load(T / f"{frozen['name']}_scores_{p}.npy")
    y, _, _, starts, ends, ref, _ = targets(p)
    truth = np.load(LEGACY / f"dog-cascade-v1/results/{p}_truth.npz")
    assert np.array_equal(y, truth["y"])
    durations = truth["duration"]
    pos_short = y & (durations <= 0.350000001)
    in_empty = np.repeat([not r for r in ref], ends - starts)
    near = np.zeros(len(y), bool)
    for lo, hi, r in zip(starts, ends, ref, strict=True):
        t = np.arange(hi - lo) / 2
        for a, b in r:
            # Negative windows at most half a second away from any dog interval.
            near[lo:hi] |= (t + 1 >= a - 0.500000001) & (t <= b + 0.500000001)

    def count(x):
        return int(np.count_nonzero(x))

    def details(t):
        m = z >= t
        fp = m & ~y
        fn = ~m & y
        d = {
            "tp": count(y & m),
            "fp": count(fp),
            "fn": count(fn),
            "fp_empty": count(fp & in_empty),
            "fp_near": count(fp & near),
            "fp_elsewhere": count(fp & ~near & ~in_empty),
            "fn_le350ms": count(fn & pos_short),
            "fn_gt350ms": count(fn & ~pos_short),
        }
        assert d["fp_empty"] + d["fp_near"] + d["fp_elsewhere"] == d["fp"]
        for label in ("Speech", "Cat", "dog_noise"):
            if label in truth:
                d["fp_with_" + label] = count(fp & truth[label])
        return d

    need = (9 * count(y) + 9) // 10
    at90 = np.sort(z[y])[-need]
    return {
        "mode": mode,
        "positive_le350ms": count(pos_short),
        "deployed": details(cut),
        "diagnostic_at_90_recall": details(at90),
    }


if __name__ == "__main__":
    out = {
        key: {p: breakdown(key, p) for p in ("test", "fresh") if p in splits}
        for key, splits in load("report").items()
    }
    (T / "errors.json").write_text(json.dumps(out, indent=2) + "\n")
