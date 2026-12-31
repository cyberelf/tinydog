"""Add evidence from learned integer frame rules, within the same table budget."""

from pathlib import Path

import numpy as np
from audio4 import ROOT, R, dump, loadjson
from extract import features, lib, score
from grow import grow
from prep import metadata
from support import TRAIN, labels, ptr
from train import DEV, carry, first, selection_value, summary


def frames(k):
    p = Path(k + ".frames.npy")
    if not p.exists():
        x = features(k, "int8")
        a = np.empty((len(x), 49, 32), "u1")
        lib().g_frames.restype = None
        lib().g_frames(ptr(x), len(x), ptr(a))
        np.save(p, a)
    return np.load(p, mmap_mode="r")


def enhanced(k, cfg):
    x = frames(k).reshape(-1, 32)
    val = score(x, np.asarray(cfg["frame"], "u1"), 3).reshape(-1, 49)
    a = np.clip((val + 1024) >> 3, 0, 255)
    sums = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)

    def running(n):
        return (sums[:, n:] - sums[:, :-n]).max(1) // n

    extra = np.stack(
        [
            a.sum(1) // 49,
            a.min(1),
            a.max(1),
            a.ptp(1),
            np.abs(np.diff(a, axis=1)).sum(1) // 48,
            running(4),
            running(12),
        ],
        axis=1,
    ).astype("u1")
    return np.column_stack((features(k, "mel"), extra))


def learn_frame(recipe):
    rng = np.random.default_rng(9964 + recipe)
    data = []
    ys = []
    for k, n in zip(
        TRAIN,
        [(175000, 198000, 25000, 89000, 36000), (91000, 280000, 53000, 64000, 29000)][
            recipe
        ],
    ):
        x = frames(k)
        y = metadata(k)["frames"]
        # 32 ms mel windows start every 20 ms. 10 ms annotation grid.
        tag = np.maximum.reduce([y[:, b : b + 98 : 2] for b in range(4)])
        idx = rng.choice(tag.size, n, replace=False)
        data.append(x.reshape(-1, 32)[idx])
        ys.append(tag.ravel()[idx])
    y = np.concatenate(ys)
    return grow(
        np.vstack(data),
        y,
        np.where(y, 3, 1).astype("f"),
        3,
        64,
        1000 + recipe,
        lr=0.19,
        try_n=24,
        batch=20000,
    )


def train_pulse():
    base = loadjson(ROOT / "models/mel_first.json")
    y = np.concatenate([labels(k) for k in TRAIN])
    best = None
    search = []
    for r in (0, 1):
        prog = learn_frame(r)
        for size in (24, 64):
            cfg = {"frame": prog[:size].tolist()}
            feat = {k: enhanced(k, cfg) for k in (*TRAIN, *DEV)}
            x = np.vstack([feat[k] for k in TRAIN])
            budget = 2048 - prog[:size].nbytes
            for idx, plan in enumerate(
                (
                    (1, 1.2, 0.2, 0.5, 0.2),
                    (1, 2.1, 0.25, 0.8, 0.25),
                    (1, 0.56, 0.09, 0.3, 0.08),
                )
            ):
                w = np.concatenate(
                    [np.full(len(labels(k)), a, dtype="f") for k, a in zip(TRAIN, plan)]
                )
                w[y] *= 1.8
                for d in (2, 3, 4):
                    nt = min(180, budget // (2 * d + (1 << d)))
                    for seed in (441, 2027):
                        forest = grow(
                            x, y, w, d, nt, seed, lr=0.2, reg=2.5, batch=17500, try_n=52
                        )
                        for n in sorted(
                            {min(nt, t) for t in (16, 32, 50, 72, 100, 128, nt)}
                        ):
                            plain = {k: score(feat[k], forest[:n], d) for k in DEV}
                            for h in (-1, 0, 96, 224):
                                z = {k: carry(plain[k], h, first(k)) for k in DEV}
                                t = summary(z, (990, 995, 980))
                                val = selection_value(t)
                                b = forest[:n].nbytes + 14 * size
                                search.append([r, size, idx, d, seed, n, h, b, val])
                                if best is None or (val, -b) > (
                                    best["objective"],
                                    -best["table_bytes"],
                                ):
                                    best = dict(
                                        cfg,
                                        recipe=r,
                                        depth=d,
                                        seed=seed,
                                        count=n,
                                        profile=idx,
                                        margin=h,
                                        table_bytes=b,
                                        objective=val,
                                        deploy=summary(z),
                                        trees=forest[:n].tolist(),
                                    )
            print("best", r, size, best["objective"], best["deploy"]["990"], flush=True)
    dump(
        R / "pulse_search.json",
        {
            "columns": [
                "recipe",
                "frames",
                "profile",
                "depth",
                "seed",
                "count",
                "margin",
                "bytes",
                "objective",
            ],
            "tries": search,
        },
    )
    dump(ROOT / "models/pulse.json", best)
    winner = best if best["objective"] > base["objective"] else base
    print("selected", len(search), "frame" in winner, winner["deploy"]["990"])
    dump(ROOT / "models/mel.json", winner)


if __name__ == "__main__":
    train_pulse()
