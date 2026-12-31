"""Partial-overlap screen for re-used effects, clips and alternate audio encodings.
Discover by acoustic landmarks, confirm with independently aligned waveform samples.
No class labels are used, and none of these scores become recognizer inputs.
"""

import argparse
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
from cache11 import CACHE, index
from learning import save
from marks14 import STORE, WINDOW, make
from scipy.signal import fftconvolve

from domain14 import RES

BITS = np.array([i.bit_count() for i in range(65536)], dtype="u1")


def load(parts):
    pack = []
    for j, p in enumerate(parts):
        make(p)
        with np.load(STORE / (p + ".npz")) as q:
            pack.append(
                dict(
                    x=q["x"],
                    t=q["t"],
                    code=q["code"],
                    id=q["id"],
                    source=np.full(len(q["id"]), p, dtype="U14"),
                )
            )
    return {k: np.concatenate([d[k] for d in pack]) for k in pack[0]}


def shortlist(a, b, same, minimum):
    best = {}
    for c in range(16):
        order = np.argsort(b["code"][:, c], kind="stable")
        count = np.bincount(b["code"][:, c], minlength=65536)
        start = count.cumsum() - count
        for i in range(0, len(a["id"]), 16000):
            keys = a["code"][i : i + 16000, c]
            repeats = count[keys]
            repeats = np.where(repeats <= 64, repeats, 0)
            ids = np.arange(i, i + len(keys)).repeat(repeats)
            begin = repeats.cumsum() - repeats
            j = order[np.arange(len(ids)) + np.repeat(start[keys] - begin, repeats)]
            if same:
                mask = (ids < j) & (
                    (a["id"][ids] != b["id"][j]) | (a["source"][ids] != b["source"][j])
                )
                ids, j = ids[mask], j[mask]
            # Compare eight independent groups, using only groups different from c.
            cols = (np.arange(8) + c + 1) % 16
            dis = BITS[a["code"][ids[:, None], cols] ^ b["code"][j[:, None], cols]].sum(
                1
            )
            mask = dis <= 32
            aa, bb = ids[mask], j[mask]
            for h in range(0, len(aa), 2000):
                u, v = aa[h : h + 2000], bb[h : h + 2000]
                z = np.einsum("ij,ij->i", a["x"][u].astype("f"), b["x"][v].astype("f"))
                for pick in np.flatnonzero(z > minimum):
                    l, r = u[pick], v[pick]
                    left = (str(a["source"][l]), int(a["id"][l]))
                    right = (str(b["source"][r]), int(b["id"][r]))
                    ua, ub = int(a["t"][l]), int(b["t"][r])
                    pair = (left, right)
                    ref = (pair, round((ua - ub) / 3200))
                    row = (float(z[pick]), ua, ub)
                    if ref not in best or row > best[ref]:
                        best[ref] = row
    return best


@lru_cache(None)
def blocks(p):
    m = index(p)
    x = np.memmap(CACHE / p / "pcm.bin", dtype="f", mode="r").reshape(-1, 160000)
    starts = np.asarray([z[0] for z in m["chunks"]])
    return m, starts, x


@lru_cache(96)
def audio(key):
    p, i = key
    m, starts, x = blocks(p)
    _, n, a, b = m["files"][i]
    q, r = np.searchsorted(starts, [a, b])
    z = np.concatenate(
        [x[j, 640 * m["chunks"][j][2] : 640 * m["chunks"][j][3]] for j in range(q, r)]
    )[:n]
    if len(z) != n:
        raise ValueError("short data")
    out = np.pad(z.astype("d"), (WINDOW, WINDOW))
    return out


def verify(a, b, t, u):
    width = WINDOW
    gap = 1600
    l = t + width // 2
    r = u + width // 2 - gap
    x = a[l : l + width]
    y = b[r : r + width + 2 * gap]
    # Center each possible placement. Allow either signal polarity.
    xx = x - x.mean()
    ex = max(1.0e-13, xx @ xx)
    norm = np.r_[0.0, np.cumsum(y * y)]
    mean = np.r_[0.0, np.cumsum(y)]
    ey = norm[width:] - norm[:-width] - (mean[width:] - mean[:-width]) ** 2 / width
    sim = fftconvolve(y, xx[::-1], mode="valid") / np.sqrt(ex * np.maximum(1.0e-13, ey))
    i = int(np.argmax(abs(sim)))
    if abs(sim[i]) < 0.76:
        return None
    z = y[i : i + width]
    a0 = xx.reshape(8, -1)
    b0 = (z - z.mean()).reshape(8, -1)
    rms = np.sqrt((a0**2).sum(1) * (b0**2).sum(1))
    corr = np.sign(sim[i]) * (a0 * b0).sum(1) / np.maximum(rms, 1.0e-12)
    active = (rms > 0.002 * rms.max()) & (corr >= 0.69)
    if active.sum() < 3:
        return None
    lag = t - u + gap - i
    return dict(
        left_s=t / 16000,
        right_s=(u - gap + i) / 16000,
        lag_samples=lag,
        ncc=round(float(sim[i]), 6),
        active=int(active.sum()),
    )


def scan(left, right, key):
    same = left == right
    if not same and set(left) & set(right):
        raise ValueError("part overlap")
    a = load(left)
    b = a if same else load(right)
    print("search", key, len(a["x"]), len(b["x"]), time.strftime("%T"), flush=True)
    minimum = 0.81 if key in ("pilot14", "vocal_duplicates14") else 0.92
    hits = shortlist(a, b, same, minimum)
    print("shortlist", key, len(hits), time.strftime("%T"), flush=True)
    pairs = {}
    for (pair, offset), (strength, t, u) in sorted(hits.items()):
        l, r = pair
        keep = verify(audio(l), audio(r), t, u)
        if keep is None:
            continue
        if pair in pairs and abs(pairs[pair]["ncc"]) >= abs(keep["ncc"]):
            continue
        pairs[pair] = dict(a=l, b=r, shape=round(strength, 6), **keep)
    evidence = sorted(pairs.values(), key=lambda z: -abs(z["ncc"]))
    private = STORE / (key + ".json")
    save(evidence, private)
    summary = []
    buckets = defaultdict(list)
    for row in evidence:
        buckets[row["a"][0], row["b"][0]].append(row)
    for (p, q), values in sorted(buckets.items()):
        clear = [r for r in values if abs(r["ncc"]) >= 0.90]
        summary.append(
            dict(
                left=p,
                right=q,
                possible=len(values),
                high_corr=len(clear),
                left_files=len({r["a"] for r in clear}),
                right_files=len({r["b"] for r in clear}),
                max_correlation=max(abs(r["ncc"]) for r in values),
            )
        )
    print("retained", len(evidence), summary[:4], flush=True)
    save(
        dict(
            left=left,
            right=right,
            window_s=0.8,
            descriptor=minimum,
            possible=0.76,
            high=0.90,
            candidate_offsets=len(hits),
            pairs=len(evidence),
            overlaps=summary,
        ),
        RES / (key + ".json"),
    )
    return evidence


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "task",
        choices=[
            "pilot",
            "evaluation",
            "development",
            "additional",
            "internal",
            "calibration",
        ],
    )
    a = ap.parse_args()
    training = ["strong", "room", "extra", "animal", "background", "supplement"]
    development = ["cal", "valid", "weak", "animaldev"]
    historical = ["test", "fresh", "external", "public"]
    if a.task == "pilot":
        results = scan(["supplement"], ["supplement"], "pilot14")
        print(
            "known repeat", [r for r in results if {r["a"][1], r["b"][1]} == {857, 871}]
        )
        scan(["supplement", "strong"], ["valid", "test"], "vocal_duplicates14")
    elif a.task == "evaluation":
        scan(training + development, historical, "eval_duplicates14")
    elif a.task == "development":
        scan(training, development, "dev_duplicates14")
    elif a.task == "calibration":
        scan(development, development, "calibration_duplicates14")
    elif a.task == "additional":
        scan(["synthetic", "domestic"], historical + development, "new_duplicates14")
    else:
        scan(historical, historical, "internal_duplicates14")
