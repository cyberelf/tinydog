"""Stratified cross-dog validation and refit. Fold -1 is never used here."""

import sys
import time

import numpy as np
from audio_data import transform
from nets import CNN, augment, infer, mx, nn, rates, schedule, setup


def train(key, fold, seed, path=None):
    arch, mode, augment_level, volume = key.split("-")
    d = dict(np.load("breed.npz"))
    val = np.where(d["fold"] == fold)[0] if fold >= 0 else np.empty(0, int)
    if volume == "more":
        new = dict(np.load("extra.npz"))
        d = {k: np.concatenate([d[k], new[k]]) for k in d}
    tr = np.where((d["fold"] >= 0) & (d["fold"] != fold))[0]
    assert not set(d["group"][tr]) & set(d["group"][val])
    classes = [tr[d["b"][tr] == c] for c in range(5)]
    x = transform(d["x"], mode.replace("pitch", ""))
    if "pitch" in mode:
        f = np.load("breed_pitch.npy")
        if volume == "more":
            f = np.concatenate([f, np.load("extra_pitch.npy")])
        x = np.stack([x, f], axis=-1)
    y = d["b"].astype(np.int32)
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    m = CNN(arch, 5, channels=2 if "pitch" in mode else 1)

    def loss(model, v, t):
        return nn.losses.cross_entropy(
            model(v), t, label_smoothing=0.06, reduction="mean"
        )

    opt, run = setup(m, loss)
    epochs, steps = (24, 34) if volume == "more" else (21, 23)
    for ep in range(epochs):
        opt.learning_rate = schedule(ep, epochs)
        for _ in range(steps):
            idx = np.concatenate([rng.choice(pool, 20) for pool in classes])
            run(augment(x[idx], rng, int(augment_level)), y[idx])
    if path:
        m.save_weights(str(path))
    if len(val):
        z = infer(m, x[val])
        assert np.isfinite(z).all()
        return val, z


def cv(key, seed):
    tic = time.time()
    d = dict(np.load("breed.npz"))
    z = np.zeros((len(d["fold"]), 5), "f")
    q = d["fold"] >= 0
    for i in range(5):
        v, out = train(key, i, seed + i)
        z[v] = out
        print(key, i, rates(out, d["b"][v]), round(time.time() - tic, 1), flush=True)
    print("TOTAL", key, seed, rates(z[q], d["b"][q]), flush=True)
    np.save(f"cv_{key}_{seed}.npy", z)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        cv(key, 191)
