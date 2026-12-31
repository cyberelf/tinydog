"""Train only on the Barkopedia training channels. Select using its validation channels."""

import sys
import time

import numpy as np
from audio_data import transform
from nets import CNN, binary, geometry, infer, mx, nn, schedule, setup


def reduce_scores(z):
    return z.max(-1) * 0.75 + z.mean(-1) * 0.25


def train(key, seed):
    d = np.load("detect.npz")
    f = d["fold"]
    y = d["y"].astype("f")
    tr = np.where(f == 5)[0]
    va = np.where(f == 6)[0]
    arch, mode, kind = key.split("-")
    x = transform(d["x"], mode)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    kd = kind == "kd"
    frame = kind in ("frame", "kd")
    m = CNN(arch, 1, "frame" if frame else "detect")
    times = np.load("timing.npy")
    frames = times.reshape(len(times), geometry(arch)[0], -1)
    labels = np.concatenate(
        [y[:, None], frames.max(-1) * 0.60 + frames.mean(-1) * 0.40], axis=1
    )
    if kd:
        teacher = np.zeros(len(f), dtype="f")
        teacher[tr] = np.load("teachd.npy")
        labels = np.column_stack([labels, teacher])

    def bce(z, t):
        return nn.losses.binary_cross_entropy(z, t, with_logits=True, reduction="mean")

    def loss(model, v, t):
        z = model(v)
        if kd:
            score = reduce_scores(z)
            return (
                0.65 * bce(score, t[:, 0])
                + 1.4 * bce(score / 2.0, mx.sigmoid(t[:, -1] / 2.0))
                + 0.9 * bce(z, t[:, 1:-1])
            )
        if frame:
            return bce(reduce_scores(z), t[:, 0]) + 0.9 * bce(z, t[:, 1:])
        return bce(z[:, 0], t[:, 0])

    opt, run = setup(m, loss)
    epochs = 23
    neg = tr[y[tr] == 0]
    best = -1
    tic = time.time()
    for ep in range(epochs):
        m.train()
        opt.learning_rate = schedule(ep, epochs)
        for _ in range(75):
            idx = rng.choice(tr, 112, replace=False)
            v = x[idx]
            t = labels[idx].copy()
            if rng.random() < 0.35:
                v = v[:, ::-1, :].copy()
                t[:, 1:6] = t[:, 1:6][:, ::-1]
            if rng.random() < 0.45:
                # Simulate a moderately quieter interfering source in the mel domain.
                noise = x[rng.choice(neg, len(v))] - rng.uniform(
                    0.3, 1.0, (len(v), 1, 1)
                ).astype("f")
                v = np.maximum(v, noise)
            v += rng.uniform(-0.16, 0.16, (len(v), 1, 1)).astype("f") * np.linspace(
                -1, 1, 64, dtype="f"
            )
            if rng.random() < 0.6:
                j = int(rng.integers(57))
                v[:, :, j : j + int(rng.integers(2, 8))] = -0.25
            if rng.random() < 0.4:
                j = int(rng.integers(45))
                v[:, j : j + int(rng.integers(2, 5)), :] = -0.25
            run(np.clip(v, -1, 1), t)
        if (ep + 1) % 2 and ep != epochs - 1:
            continue
        z = infer(m, x[va])
        scores = reduce_scores(z)
        assert np.isfinite(z).all()
        th, metrics = binary(scores, y[va])
        s = metrics[0]
        if s > best:
            best = s
            m.save_weights(f"d_{key}_{seed}.npz")
            np.save(f"vd_{key}_{seed}.npy", z)
        print(
            key,
            seed,
            ep + 1,
            "val",
            np.round(metrics, 4),
            "best",
            round(best, 4),
            "s",
            round(time.time() - tic, 2),
            flush=True,
        )


if __name__ == "__main__":
    seed = int(sys.argv[1])
    for key in sys.argv[2:]:
        train(key, seed)
