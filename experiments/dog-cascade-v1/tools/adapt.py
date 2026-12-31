"""Secondary test of a matched CNN adapted to positives and hard household negatives."""

import time

import numpy as np
from audio4 import ROOT, R, dump
from extract import features
from nets import CNN, binary, infer, mx, nn, setup
from prep import metadata
from support import TRAIN, labels


def data(k):
    return ((features(k, "int8").astype("f") + 1) / 127.5).reshape(-1, 49, 64)


def targets(k):
    y = labels(k).astype("f")
    f = metadata(k)["frames"].astype("f").reshape(len(y), 5, -1)
    return np.column_stack([y, 0.6 * f.max(2) + 0.4 * f.mean(2)])


def objective(model, x, t):
    z = model(x)
    y = z.max(1) * 0.75 + z.mean(1) * 0.25

    def bce(a, b):
        return nn.losses.binary_cross_entropy(a, b, with_logits=True, reduction="mean")

    return bce(y, t[:, 0]) + 0.85 * bce(z, t[:, 1:])


def train():
    seed = 4225
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    model = CNN("fast", 1, "frame")
    model.load_weights(str(ROOT / "inputs/start.npz"))
    opt, run = setup(model, objective)
    arr = np.vstack([data(k) for k in TRAIN])
    target = np.vstack([targets(k) for k in TRAIN])
    p = np.concatenate(
        [
            np.full(len(labels(k)), w / len(labels(k)))
            for k, w in zip(TRAIN, (0.41, 0.34, 0.045, 0.16, 0.045))
        ]
    )
    p /= p.sum()
    valid = {k: data(k) for k in ["valid", "cal"]}
    best = -1
    start = time.time()
    trace = []
    for ep in range(18):
        model.train()
        opt.learning_rate = 0.000065 + 0.00057 * (1 + np.cos(np.pi * ep / 18))
        for ii in rng.choice(len(arr), size=(180, 192), p=p):
            x = arr[ii]
            x += rng.uniform(-0.10, 0.10, (len(x), 1, 1)).astype("f") * np.linspace(
                -1, 1, 64, dtype="f"
            )
            x += rng.uniform(-0.08, 0.08, (len(x), 1, 1)).astype("f")
            if rng.random() < 0.5:
                j = int(rng.integers(57))
                x[:, :, j : j + int(rng.integers(1, 7))] = -0.25
            if rng.random() < 0.32:
                j = int(rng.integers(44))
                x[:, j : j + int(rng.integers(1, 5)), :] = -0.25
            if rng.random() < 0.45:
                shift = rng.choice([-1, 1])
                x = np.roll(x, shift, axis=2)
                if shift == 1:
                    x[:, :, 0] = x[:, :, 1]
                else:
                    x[:, :, -1] = x[:, :, -2]
            run(np.clip(x, -1, 1), target[ii])
        row = {"epoch": ep + 1}
        for k, a in valid.items():
            z = infer(model, a)
            score = 0.75 * z.max(1) + 0.25 * z.mean(1)
            row[k] = binary(score, labels(k))[1].tolist()
        score = 0.6 * row["valid"][0] + 0.4 * row["cal"][0]
        trace.append(row)
        if score > best:
            model.save_weights(str(ROOT / "models/adapted.npz"))
            best = score
            selected = ep + 1
        print(
            ep + 1,
            round(row["valid"][0], 4),
            round(row["cal"][0], 4),
            selected,
            round(time.time() - start, 1),
            flush=True,
        )
    dump(
        R / "adaptation.json",
        {
            "selected_epoch": selected,
            "metric_order": ["best_f1", "precision", "recall"],
            "trace": trace,
        },
    )


if __name__ == "__main__":
    train()
