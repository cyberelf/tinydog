"""Tree decoder on temporal evidence, using only sounds for prediction."""

import time
from functools import lru_cache

import numpy as np
from audio4 import M, R, dump
from catboost import CatBoostClassifier
from metrics import choose
from prep import metadata
from train import DEV, TRAIN, reference


@lru_cache
def center_grid(n):
    times = (np.arange(n) + 0.5) * 10 / n
    return [times - (0.5 * j + 0.5) for j in range(19)]


def tree_features(a, b, external):
    # Pool multiple resolutions around each complete 1 s target.
    def frames(x):
        dogs = x[:, :, :8]
        return np.stack(
            [
                dogs[:, :, :4].max(2),
                dogs[:, :, 4:].max(2),
                x[:, :, 8:10].max(2),
                x[:, :, 10:12].max(2),
                x[:, :, 12:18].max(2),
                x[:, :, 18],
                x[:, :, 19],
            ],
            axis=2,
        )

    streams = [(frames(a), 2), (frames(b), 2)]
    if external is not None:
        streams.append((external[:, :, [4, 2, 8, 0, 1, 3, 5, 6, 7, 9]], 1))
    result = []
    for x, ns in streams:
        x = x.astype("f")
        core = x[:, :, :ns]
        z = []
        clip = [x.max(1), x.mean(1), core.std(1)]
        for u in center_grid(x.shape[1]):
            f = x[:, abs(u) < 0.5]
            v = clip + [f.max(1), f.mean(1)]
            for lo, hi in [
                (-0.66, 0.66),
                (-0.36, 0.36),
                (-0.50, 0),
                (0, 0.50),
                (-0.60, -0.44),
                (0.44, 0.60),
                (-1.25, -0.50),
                (0.50, 1.25),
            ]:
                slab = core[:, (u >= lo) & (u < hi)]
                v += (
                    [slab.max(1), slab.mean(1)]
                    if slab.shape[1]
                    else [np.full((len(x), ns), -8.0, "f")] * 2
                )
            z.append(np.concatenate(v, axis=1))
        result.append(np.stack(z, axis=1))
    return np.concatenate(result, axis=2)


def cache(part):
    a, b = [
        np.load(f"general_{key}_{part}.npy", mmap_mode="r")[:, :, 768:]
        for key in ("atst", "passt")
    ]
    cp = np.load(f"atst_raw_{part}.npz")["atst"]
    r, s, _ = metadata(part)["ix"].T
    x = np.concatenate(
        [
            tree_features(
                np.array(a[j : j + 200]), np.array(b[j : j + 200]), cp[j : j + 200]
            )
            for j in range(0, len(a), 200)
        ]
    )
    return x[r, s], reference(part).max(1)


def train():
    samples = {}
    for part in DEV + TRAIN:
        print(part, time.strftime("%T"), flush=True)
        samples[part] = cache(part)
    x, y = [np.concatenate([samples[p][j] for p in TRAIN]) for j in (0, 1)]
    for k, cols in [
        ("tree", 2 * (2 * 7 + 2 + 2 * 7 + 8 * 2 * 2)),
        ("tree_special", x.shape[1]),
    ]:
        log = []
        best = -1
        for seed in [146]:
            clf = CatBoostClassifier(
                iterations=400,
                learning_rate=0.075,
                depth=6,
                random_seed=seed,
                l2_leaf_reg=5,
                allow_writing_files=False,
                thread_count=5,
                verbose=100,
                border_count=64,
            )
            clf.fit(x[:, :cols], y)
            for end in [70, 125, 200, 275, 350, 400]:
                stats = {
                    p: choose(
                        clf.predict(
                            samples[p][0][:, :cols],
                            prediction_type="RawFormulaVal",
                            ntree_end=end,
                            thread_count=4,
                        ),
                        samples[p][1],
                    )
                    for p in DEV
                }
                quality = sum(q["ap"] + q["best_f1"] for q in stats.values())
                print(
                    k,
                    end,
                    round(quality, 5),
                    *[round(stats[p]["best_f1"], 4) for p in DEV],
                    flush=True,
                )
                log.append({"end": end, "stats": stats, "objective": quality})
                if quality > best:
                    model = clf.copy()
                    model.shrink(end)
                    model.save_model(str(M / (k + ".cbm")))
                    best = quality
        dump(R / (k + ".json"), log)


if __name__ == "__main__":
    train()
