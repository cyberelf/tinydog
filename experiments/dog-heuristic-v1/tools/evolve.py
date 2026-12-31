"""Evolutionary search over serialized C decision programs on training channels only."""

import argparse
import time
from pathlib import Path

import numpy as np
from audio4 import dump
from dsp import predict
from grow import grow
from samples import TRAIN, base, part, wdata
from seeds import FRAME

# Seeds come from distinct sampling distributions. Every coefficient and comparison
# is a byte; offspring mutate or combine the same representation used by the MCU.
PLANS = [
    ((1, 0.18, 0.06, 0.12, 0.06), 0.22, 1.8),
    ((1, 0.48, 0.16, 0.23, 0.12), 0.17, 2.5),
    ((1, 0.085, 0, 0.04, 0), 0.165, 2.8),
    ((1, 0.35, 0.08, 0.12, 0.09), 0.255, 3.5),
]
PROFILES = {
    "nano": (512, 375, [("nano", 0)], (1, 2, 3)),
    "micro": (1024, 530, [("micro", 0), ("nano", 0)], (2, 3, 4)),
    "four": (4096, 2820, [("fast", 24), ("fast", 65), ("field", 48)], (2, 3, 4)),
    "eight": (
        8192,
        2820,
        [("fast", 130), ("fast", 210), ("field", 96), ("calls", 48)],
        (3, 4),
    ),
    "full": (
        24576,
        2820,
        [
            ("field", 224),
            ("field", 392),
            ("calls", 128),
            ("calls", 256),
            ("calls", 448),
            ("deep", 156),
            ("deep", 276),
        ],
        (3, 4),
    ),
}


def cost(name, n):
    return 0 if n == 0 else n * (2 * FRAME[name][0] + (1 << FRAME[name][0]))


def data(name, first):
    spec = {"nano": 2, "micro": 0}.get(name, 1)
    m = {k: base(k, spec) for k in TRAIN}
    if first:
        for k, v in m.items():
            v[:, 240:] = np.load(f"aux_{k}_{name}_{first}.npy")
    return m


def search_set(m):
    clips = []
    for k in ["train", "room"]:
        v = part(k)
        a = v["dev"]
        clips.append((m[k][a], v["y"][a]))
    return np.vstack([v for v, y in clips]), [y for v, y in clips]


def rank_score(z, y):
    # Retrieval quality at three fixed quotas. Break ties by their expected class mix.
    n = int(y.sum())
    quotas = np.array([round(0.72 * n), n, round(1.28 * n)])
    cuts = np.partition(-z, quotas - 1)[quotas - 1]
    upper = z[:, None] > -cuts
    eq = z[:, None] == -cuts
    target = y[:, None]
    hits = (target & upper).sum(0) + (target & eq).sum(0) * (
        quotas - upper.sum(0)
    ) / eq.sum(0)
    return float((hits / np.minimum(n, quotas)) @ np.array([0.22, 0.56, 0.22]))


def evolve(m, depth, limit, programs, rng, rounds):
    xs, ys = search_set(m)
    # Vectorize each population member's score on the disjoint search channels.
    na = len(ys[0])

    def fit(p):
        z = predict(xs, p, depth)
        score = 0.75 * rank_score(z[:na], ys[0]) + 0.25 * rank_score(z[na:], ys[1])
        return score - 0.006 * len(p) / limit

    def small(q):
        return np.ascontiguousarray(q[:limit])

    population = {}
    for p in programs:
        for n in sorted({3, 6, 12, max(4, limit // 4), max(5, limit // 2), limit}):
            q = small(p[:n])
            population[q.tobytes()] = (fit(q), q)
    history = []
    pool = np.vstack(programs)

    def draw(p):
        return int(rng.integers(len(p)))

    for i in range(rounds + 1):
        elite = sorted(population.values(), key=lambda t: -t[0])[:10]
        history.append(
            {"generation": i, "fitness": elite[0][0], "count": len(elite[0][1])}
        )
        if i == rounds:
            break
        population = {p.tobytes(): (s, p) for s, p in elite}
        for _ in range(22):
            p = elite[int((rng.random() ** 2) * len(elite))][1].copy()
            op = int(rng.integers(7))
            if op == 0 and len(p) > 2:
                p = np.delete(p, draw(p), axis=0)
            elif op == 1 and len(p) < limit:
                p = np.vstack([p, pool[draw(pool)]])
            elif op == 2:
                p[draw(p)] = pool[draw(pool)]
            elif op == 3:
                q = elite[draw(elite)][1]
                u = draw(p)
                p = small(np.vstack([p[:u], q[min(u, len(q) - 1) :]]))
            elif op == 4:
                a = p[draw(p)]
                j = 2 * int(rng.integers(depth)) + 1
                a[j] = np.clip(
                    int(a[j]) + int(rng.choice([-12, -6, -3, -1, 1, 3, 6, 12])), 0, 255
                )
            elif op == 5:
                a = p[draw(p), 2 * depth :].view("i1")
                a[:] = np.clip(
                    np.rint(a.astype(float) * rng.choice([0.55, 0.8, 1.25, 1.55])),
                    -127,
                    127,
                )
            else:
                a = p[draw(p), 2 * depth :].view("i1")
                j = draw(a)
                a[j] = np.clip(int(a[j]) + int(rng.integers(-15, 16)), -127, 127)
            key = p.tobytes()
            if key not in population:
                population[key] = (fit(p), p)
    return elite[0][1], history


def run(tier):
    maxbytes, core, choices, depths = PROFILES[tier]
    results = []
    packed = {}
    histories = {}
    for i, (name, n) in enumerate(choices):
        features = data(name, n)
        for depth in depths:
            bytes_per = 2 * depth + (1 << depth)
            room = maxbytes - (375 if name == "nano" else core) - cost(name, n)
            limit = min(room // bytes_per, 175 if n else 96)
            if limit < 4:
                continue
            tag = f"{name}_{n}_{depth}"

            def add(label, p, tag=tag, name=name, n=n, depth=depth):
                k = tag + "_" + label
                results.append(
                    {
                        "id": k,
                        "tier": tier,
                        "bank": name,
                        "frames": n,
                        "depth": depth,
                        "rules": len(p),
                        "code_bytes": p.nbytes + cost(name, n),
                        "kind": label,
                    }
                )
                packed[k] = p

            programs = []
            for j, (plan, rate, reg) in enumerate(PLANS):
                seed = (i + 1) * 411 + 811 * j + 43 * depth + maxbytes
                x, y, w, dur = wdata(features, plan)
                if j == 3:
                    w[(dur > 0) & (dur < 0.3)] *= 1.6
                p = grow(
                    x,
                    y,
                    w,
                    depth,
                    max(limit, 28),
                    seed,
                    lr=rate,
                    batch=15700,
                    try_n=40,
                    reg=reg,
                )
                programs.append(p)
                for length in sorted({max(3, limit // 4), max(4, limit // 2), limit}):
                    add(f"seed{j}_{length}", p[:length])
            best, history = evolve(
                features,
                depth,
                limit,
                programs,
                np.random.default_rng(66347 + i * 312 + depth),
                24 if n else 45,
            )
            add("evolved", best)
            histories[tag] = history
            print(
                tier,
                tag,
                limit,
                len(best),
                history[0]["fitness"],
                history[-1]["fitness"],
                time.strftime("%T"),
                flush=True,
            )
    np.savez_compressed("pool_" + tier + ".npz", **packed)
    dump(Path("candidates_" + tier + ".json"), results)
    dump(Path("evolution_" + tier + ".json"), histories)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tiers", nargs="+", choices=list(PROFILES))
    for tier in p.parse_args().tiers:
        run(tier)
