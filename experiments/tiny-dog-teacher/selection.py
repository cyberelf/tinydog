"""Select single-window and look-ahead profiles without loading test predictions."""

import hashlib
import json

import numpy as np
from conv import aggregate
from data import ROOT, R, load, rows, signal, write
from inference import Pipeline, chunks, combine, components
from metrics import choose, objective, report


def aggregate_alert(scores, count, n):
    windows = np.lib.stride_tricks.sliding_window_view
    return np.asarray(
        [
            windows(a, n).min(1).max() if len(a) >= n else -np.inf
            for a in np.split(scores, np.cumsum(count)[:-1])
        ]
    )


def run_alert(model, split, config):
    files = {}
    for r in rows(split):
        files[r["path"]] = files.get(r["path"], 0) | int(r["dog"])
    starts = []
    count = []
    audio = []
    for p in files:
        t, x = chunks(signal(p), True)
        starts.extend(t)
        count.append(len(t))
        audio.extend(x)
    z = combine(config, model.run(np.stack(audio)))
    count = np.array(count)
    y = np.array(list(files.values()))
    np.savez_compressed(
        R / ("alert_" + split + ".npz"),
        scores=z,
        count=count,
        y=y,
        starts=starts,
        files=np.array(list(files)),
    )
    return z, count, y


def lock_alert(config):
    z, count, y = run_alert(Pipeline(config["weights"]), "valid", config)
    assert len(count) == 200
    trials = []
    for n in range(1, 6):
        s = aggregate_alert(z, count, n)
        cuts = np.unique(s[np.isfinite(s)]).astype(float)
        for c in (cuts[1:] + cuts[:-1]) / 2:
            m = report(s, y, c)
            trials.append(dict(n=n, **m))
    op = max(trials, key=lambda m: (min(m["recall"], m["precision"]), m["f1"], -m["n"]))
    print("alert", op, flush=True)
    return op


def lock():
    configs = {}
    out = components("valid")
    y = load("valid", "time").max(1)
    for key, values in out.items():
        np.testing.assert_allclose(values, np.load(key + "_valid.npy"), atol=0.0001)

    def option(weights):
        z = combine(dict(weights=weights), out)
        result = choose(z, y)
        print(
            weights,
            round(objective(result), 5),
            round(result["precision"], 4),
            round(result["recall"], 4),
            round(result["p_at_r90"], 4),
            flush=True,
        )
        return dict(weights=weights, **result, score=objective(result))

    configs["cnn"] = option({"conv720": 1.0})
    configs["transfer"] = option({"beats1": 1.0})
    configs["transfer_context"] = option({"beats2": 1.0})
    configs["mirror"] = option({"mirror": 1.0})

    def blend(weights):
        return option(
            {key: w / float(np.std(aggregate(out[key]))) for key, w in weights.items()}
        )

    one = ["cnn", "transfer", "mirror"]
    two = ["transfer_context"]
    for k, choices in [("beats1", one), ("beats2", two)]:
        for w in [0.15, 0.25, 0.50]:
            label = k + "_" + str(w)
            configs[label] = blend({"conv720": w, k: 1.0 - w})
            choices.append(label)
    for label, weights in [
        ("views", {"beats1": 0.5, "mirror": 0.5}),
        ("all_views", {"beats1": 0.4, "mirror": 0.4, "conv720": 0.2}),
    ]:
        configs[label] = blend(weights)
        one.append(label)

    def pick(labels):
        # Prefer fewer forward passes if validation scores differ by under 0.15 points.
        best = max(configs[k]["score"] for k in labels)
        near = [configs[k] for k in labels if configs[k]["score"] >= best - 0.0015]
        return min(
            near,
            key=lambda z: (sum(1 for k in z["weights"] if k != "conv720"), -z["score"]),
        )

    configs["single"] = pick(one)
    configs["context"] = pick(two)
    print("single", configs["single"], "context", configs["context"], flush=True)
    configs["alert"] = lock_alert(configs["single"])
    configs["hashes"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted((ROOT / "models").iterdir())
        if f.is_file()
    }
    (ROOT / "lock.json").write_text(json.dumps(configs, indent=2) + "\n")
    write("valid_scores.json", {k: v for k, v in configs.items() if k != "hashes"})
    np.savez_compressed(R / "windows_valid.npz", y=y, **out)


if __name__ == "__main__":
    lock()
