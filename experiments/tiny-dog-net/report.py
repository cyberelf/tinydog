"""Choose on development folds only. Score the untouched groups with the refitted models."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from common import CANDIDATES, MODELS, RESULTS, load, quality, score
from export import run
from firmware import stage
from prepare import table
from train import Net, infer

NAMES = ["pico"] + CANDIDATES + ["wide"]


def read(p):
    return json.loads(Path(p).read_text())


def save(name, data):
    (RESULTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def choose():
    folds = []
    for i in range(5):
        main = read(f"val{i}.json")
        main.update({s: read(f"validation_{s}{i}.json") for s in ["pico", "wide"]})
        folds.append({n: main[n] for n in NAMES})
    rows = []
    avg = {}
    for n in NAMES:
        for i, fold in enumerate(folds):
            m = fold[n]
            v = m["validation"]
            rows.append(
                [
                    n,
                    i,
                    read(f"{n}{i}.json")["epoch"],
                    m["bytes"],
                    v["top1"],
                    v["balanced"],
                    v["top2"],
                    v["f1"],
                ]
            )
        avg[n] = {
            k: float(np.mean([r[n]["validation"][k] for r in folds]))
            for k in ["top1", "top2", "balanced", "f1"]
        }
        avg[n]["bytes"] = folds[0][n]["bytes"]
    choices = [n for n in NAMES if avg[n]["bytes"] <= 24 * 1024]
    # Noninferiority margins in absolute points, applied only to validation.
    accepted = [
        n
        for n in choices
        if all(
            avg[n][k] >= max(avg[s][k] for s in choices) - 0.02 for k in ["top1", "f1"]
        )
    ]
    if not accepted:
        accepted = [max(choices, key=lambda n: quality(avg[n]))]
    selected = min(accepted, key=lambda n: (avg[n]["bytes"], -quality(avg[n])))
    table(
        "cross_validation.csv",
        "model fold epoch bytes top1 balanced top2 detection_f1",
        rows,
    )
    save("selection.json", dict(chosen=selected, eligible=accepted, mean=avg))
    print("Selected", selected, avg, flush=True)
    return selected


def extra_metrics(logits, d, ids, threshold):
    groups = d["group"][ids]
    b = d["b"][ids]
    y = d["y"][ids]
    pred = logits[:, 1:].argmax(1)
    hit = pred == b
    det = logits[:, 0] >= threshold
    breed = b >= 0
    dogs = np.unique(groups[breed])
    channels = np.unique(groups[~breed])
    majority = [
        int(logits[groups == g, 1:].mean(0).argmax() == b[groups == g][0]) for g in dogs
    ]
    rng = np.random.default_rng(321)

    def bootstrap(items):
        a = np.array(items)
        mat = a[rng.integers(len(a), size=(4000, len(a)))].sum(1)
        return np.quantile(mat[:, 0] / mat[:, 1], [0.025, 0.975]).tolist()

    top_ci = bootstrap(
        [(int(hit[groups == g].sum()), int((groups == g).sum())) for g in dogs]
    )
    f1_ci = bootstrap(
        [
            (
                2 * int((y[groups == g] * det[groups == g]).sum()),
                int(y[groups == g].sum() + det[groups == g].sum()),
            )
            for g in channels
        ]
    )
    recall_by_tag = {
        t: float(det[d["tag"][ids] == t].mean())
        for t in ["dog", "dog_noise", "breed", "background"]
    }
    return dict(
        boot_top1=top_ci,
        boot_f1=f1_ci,
        dogs=len(dogs),
        channels=len(channels),
        correct_pooled=sum(majority),
        breed_and_detection=int((breed & hit & det).sum()),
        positive_by_tag=recall_by_tag,
    )


def main():
    winner = choose()
    d = load(7)
    ids = d["test"]
    final = read("val7.json")
    all_results = {}
    lossless = {}
    for n in NAMES:
        meta = final[n]
        file = Path(f"{n}7.tflite")
        model = file.read_bytes()
        (MODELS / f"{n}.tflite").write_bytes(model)
        th = meta["validation"]["threshold"]
        z, info = run(model, d["x"][ids])
        s = score(z, d["b"][ids], d["y"][ids], th)
        m = Net(n)
        m.load_weights(f"{n}7.npz")
        fp = score(
            infer(m, d["x"][ids]),
            d["b"][ids],
            d["y"][ids],
            meta["float_validation"]["threshold"],
        )
        h = hashlib.sha256(model).hexdigest()
        all_results[n] = dict(
            **meta, sha256=h, test=s, float_test=fp, **extra_metrics(z, d, ids, th)
        )
        lossless[n] = np.rint(z / info["output"][0] + info["output"][1]).astype("int8")
        print(
            n,
            len(model),
            " ".join(
                f"{k}={s[k]:.4f}"
                for k in ["precision", "recall", "f1", "top1", "top2", "balanced"]
            ),
            flush=True,
        )
        if n == winner:
            save("frontend.json", stage(model, th))
            shutil.copyfile(f"{n}7.npz", MODELS / "selected_weights.npz")
            table(
                "predictions.csv",
                "window_index group breed dog tag logit detection top1 top2",
                [
                    (
                        i,
                        d["group"][i],
                        d["b"][i],
                        d["y"][i],
                        d["tag"][i],
                        float(v[0]),
                        int(v[0] >= th),
                        *np.argsort(-v[1:], kind="stable")[:2],
                    )
                    for i, v in zip(ids, z, strict=True)
                ],
            )
    np.savez_compressed(RESULTS / "test_outputs.npz", windows=ids, **lossless)
    save("metrics.json", all_results)
    save(
        "training.json",
        {
            f"{n}_{i}": read(f"{n}{i}.json")
            for i in [0, 1, 2, 3, 4, 7]
            for n in ["teacher"] + NAMES
        },
    )
    print(all_results[winner]["test"])


if __name__ == "__main__":
    main()
