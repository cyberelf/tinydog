"""Select a separate operating point for each latency limit using only two development partitions."""

import datetime
import json

import numpy as np

import tag_head
from data import ROOT, load, write
from inference import cached, combine, digest
from metrics import choose, report
from third import FIT, RUNS


def mean(*keys):
    return {k: 1 / len(keys) for k in keys}


def mix(a, b, w):
    return {
        k: (1 - w) * a.get(k, 0.0) + w * b.get(k, 0.0)
        for k in dict.fromkeys([*a, *b])
        if ((1 - w) * a.get(k, 0.0) + w * b.get(k, 0.0)) > 0
    }


def candidates(mode):
    if mode == "single":
        groups = [mean("solo"), mean("solo2"), mean("solo", "solo2")]
        base = "v2_single"
        tag = "tag1"
    else:
        conv = mean("control", "noise", "joint", "joint2")
        multi = mean("joint", "joint2")
        groups = [
            conv,
            multi,
            mean("joint2"),
            mean("control", "joint2"),
            mix(conv, mean("home"), 0.25),
        ]
        base = "v2_context"
        tag = "tag3"
        if mode == "wide":
            wide = mean("wideA", "wideB")
            groups = [
                wide,
                mean("wideB"),
                mix(wide, conv, 0.45),
                mix(wide, mean("joint2"), 0.45),
            ]
            tag = "tag9"
    for g in groups:
        for augment in [0, 0.25]:
            new = mix(g, mean(tag), augment)
            for w in (0, 0.25, 0.45, 0.60, 0.75):
                yield mix(new, mean(base), w)


def summary(z, labels):
    # Use a midpoint producing the same validation calls as the chosen recall-constrained cut.
    a, b = z
    va, cal = labels
    z1 = choose(a, va)
    z2 = choose(b, cal[:, 0])
    cut = z1["recall_cut"]
    below = a[a < cut]
    t = (float(below.max()) + cut) / 2 if len(below) else cut
    first = report(a, va, t)
    second = report(b, cal[:, 0], t)
    first.update(ap=z1["ap"])
    second.update(ap=z2["ap"])
    spoken = (cal[:, 0] == 1) & (cal[:, 2] == 1)
    cat = (cal[:, 0] == 0) & (cal[:, 1] == 1)
    pred = b >= t
    second.update(
        speech_tp=int(pred[spoken].sum()),
        speech_n=int(spoken.sum()),
        cat_fp=int(pred[cat].sum()),
        cat_n=int(cat.sum()),
    )
    # Prefer candidates achieving both 90% on the original validation set, then
    # reward precision-recall performance on both sets and the two error categories.
    quality = (
        0.26 * first["f1"]
        + 0.14 * first["precision"]
        + 0.18 * second["ap"]
        + 0.19 * second["f1"]
        + 0.08 * min(second["precision"], second["recall"])
        + 0.075 * pred[spoken].mean()
        + 0.075 * (1 - pred[cat].mean())
    )
    assert first["recall"] >= 0.90
    return {"threshold": t, "valid": first, "cal": second, "quality": float(quality)}


def main():
    assert not (ROOT / "selection.json").exists()
    keys = [*RUNS, *tag_head.RUNS]
    v = dict(np.load(ROOT / "v2/valid_raw.npz"))
    c = dict(np.load("cal_base.npz"))
    for k in keys:
        with np.load("dev_" + k + ".npz") as z:
            if "valid" in z:
                v[k] = z["valid"]
            c[k] = z["cal"]
    v.update(cached("valid", ["home"]))
    y = (load("valid", "time").max(1), load("cal", "tags").max(2))
    check = {k: summary((v[k], c[k]), y) for k in c}
    write("components.json", check)
    cfg = {}
    for mode in ("single", "context", "wide"):
        trials = []
        for raw in candidates(mode):
            weights = {k: w / float(v[k].std()) for k, w in raw.items()}
            res = summary([combine(weights, scores) for scores in (v, c)], y)
            trials.append(dict(weights=weights, fractions=raw, **res))
        selected = max(
            trials, key=lambda t: (t["valid"]["precision"] >= 0.9, t["quality"])
        )
        cfg[mode] = selected
        write("options_" + mode + ".json", trials)
        print(mode, selected["fractions"], flush=True)
        for split in ("valid", "cal"):
            print(split, selected[split], flush=True)
    cfg["frozen_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    files = [ROOT / "protocol_v3.json", ROOT / "lock.json", *sorted(FIT.glob("*"))]
    cfg["hashes"] = {str(p.relative_to(ROOT)): digest(p) for p in files}
    with (ROOT / "selection.json").open("x") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
