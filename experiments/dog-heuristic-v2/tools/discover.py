"""Select complementary symbolic features using only source-held-out training examples."""

import numpy as np
from audio4 import R, dump, loadjson
from dsp import expressions, waves
from groups import part

LAGS = [*range(1, 33), *range(34, 65, 2), *range(68, 129, 4)]
BASE_NAMES = ["level", "zero", "crest", "peak"]


def name(j):
    if j < 64:
        return "D" + str(LAGS[j])
    if j < 68:
        return BASE_NAMES[j - 64]
    a = j - 68
    return name((64, 0, 6, 65)[a % 4]) + "[-" + str((1, 3, 8)[a // 4]) + "]"


def fmt(t, spec=False):
    s = []
    for x in t:
        if x < 512:
            s.append(("S" + str(x) if spec else name(x)) if x < 256 else str(x - 256))
        else:
            b = s.pop()
            a = s.pop()
            fn = [
                "avg",
                "absdiff",
                "min",
                "max",
                "sub0",
                "mul8",
                "contrast",
                "add255",
                "ratio",
            ][x - 512]
            s.append(f"{fn}({a},{b})")
    return s[0]


def simplify(t):
    st = []
    for x in t:
        if x < 512:
            st.append((x,))
            continue
        b = st.pop()
        a = st.pop()
        if len(a) == len(b) == 1 and min(*a, *b) >= 256:
            p = a[0] - 256
            q = b[0] - 256
            k = [
                (p + q) // 2,
                abs(p - q),
                min(p, q),
                max(p, q),
                max(0, p - q),
                p * q // 256,
                (256 + p - q) // 2,
                min(255, p + q),
                255 * p // (1 + p + q),
            ][x - 512]
            st.append((256 + k,))
        elif a == b and x in (512, 514, 515):
            st.append(a)
        elif a == b and x in (513, 516, 518):
            st.append((384 if x == 518 else 256,))
        else:
            if x in (512, 513, 514, 515, 517, 519) and a > b:
                a, b = b, a
            st.append((*a, *b, x))
    return st[0]


def held(key, spec):
    v = part(key)
    x = v["dev"]
    r = v["right"][x]
    ids = np.unique(np.r_[r - 1, r])
    assert len(ids) == np.searchsorted(ids, r[-1]) + 1
    return {
        "f": waves(key, spec)[ids].reshape(-1, 80),
        "y": v["y"][x],
        "right": np.searchsorted(ids, r),
        "tags": v["tags"][ids].ravel().astype(bool),
    }


def auc(x, y):
    # Exact AUC with ties worth half a win. Compute one column at a time.
    pos = np.bincount(x[y], minlength=256)
    neg = np.bincount(x[~y], minlength=256)
    return float(pos @ (np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum()))


def selection(spec=False):
    initial = loadjson(R / ("spectrum_evolution.json" if spec else "evolution.json"))
    pool = {}
    for island in initial:
        seq = [a[1] for a in island["hall"][:9]] + [a[3] for a in island["trace"][::16]]
        for code in seq:
            t = simplify(code)
            if len(t) > 1 and min(t) < 256:
                pool.setdefault(t, [island["family"], island["seed"]])
    print(len(pool), "unique archive trees", flush=True)
    data = [held(k, spec) for k in ("train", "room")]
    rng = np.random.default_rng(678)
    # No validation or test file is used in this entire ranking step.
    subset = [
        np.r_[
            rng.choice(np.flatnonzero(v["tags"] == 1), 4096),
            rng.choice(np.flatnonzero(v["tags"] == 0), 4096),
        ]
        for v in data
    ]
    keys = list(pool)
    panel = np.vstack([v["f"][ids] for v, ids in zip(data, subset)])
    z = expressions(panel, keys)
    by = []
    for i, t in enumerate(keys):
        scores = [auc(a[:, i], np.arange(len(a)) < 4096) for a in np.split(z, 2)]
        left, right = scores
        by.append(
            {
                "index": i,
                "tree": list(t),
                "source": pool[t],
                "formula": fmt(t, spec),
                "frames": scores,
                "quality": 0.48 * left
                + 0.37 * right
                + 0.15 * min(scores)
                - 0.00032 * (len(t) // 2),
            }
        )
    sorted_by = sorted(by, key=lambda a: -a["quality"])

    # Greedy novelty bonus discourages filling a detector with equivalent formulas.
    def diverse(allowed, n):
        ids = np.array(
            [a["index"] for a in sorted_by if allowed(a["tree"])][:780], dtype=int
        )
        x = z[::5, ids].T.copy().T.astype("f")
        x -= x.mean(0)
        x /= np.maximum(1.0, np.linalg.norm(x, axis=0))
        quality = np.array([by[i]["quality"] for i in ids])
        out = []
        penalty = np.zeros_like(quality)
        for _ in range(min(n, len(ids))):
            ix = int((quality - penalty).argmax())
            out.append(by[ids[ix]])
            quality[ix] = -100
            corr = abs(x[:, ix] @ x)
            penalty = np.maximum(penalty, 0.13 * corr**3)
        return out

    def simple(t):
        return max(k for k in t if k < 256) < 64

    def ordinary(t):
        return max(k for k in t if k < 256) < 68

    if spec:
        sets = {
            "all": diverse(lambda t: True, 36),
            "short": diverse(lambda t: len(t) <= 13, 24),
        }
        dump(R / "spectrum_features.json", {"archive": len(keys), "sets": sets})
        for key, items in sets.items():
            print(key, len(items), items[0]["formula"], items[0]["quality"])
        return
    sets = {
        "compact": diverse(lambda t: simple(t) and len(t) <= 13, 24),
        "shape": diverse(ordinary, 36),
        "context": diverse(lambda t: True, 56),
        "timed": diverse(lambda t: not ordinary(t), 30),
    }
    # Independently rank short expression detectors by maximum over the two halves.
    shortlist = []
    short = [a for a in sorted_by if simple(a["tree"]) and len(a["tree"]) <= 17]
    for j in range(0, len(short), 40):
        rows = short[j : j + 40]
        scored = []
        for d in data:
            block = (
                expressions(d["f"], [a["tree"] for a in rows])
                .reshape(-1, 25, len(rows))
                .max(1)
            )
            r = d["right"]
            w = np.maximum(block[r - 1], block[r])
            scored.append([auc(w[:, i], d["y"]) for i in range(len(rows))])
        for a, x, y in zip(rows, *scored):
            shortlist.append(
                dict(
                    a,
                    window_auc=[x, y],
                    rank=0.72 * x + 0.28 * y - 0.001 * (len(a["tree"]) // 2),
                )
            )
    uniq = {}
    for a in sorted(shortlist, key=lambda a: -a["rank"]):
        uniq.setdefault(tuple(a["window_auc"]), a)
    tiny = list(uniq.values())
    sets["tiny"] = tiny[:80] + [x for x in tiny[80:] if len(x["tree"]) <= 9][:32]
    dump(R / "features.json", {"archive": len(keys), "sets": sets})
    for key, items in sets.items():
        print(key, len(items), items[0]["formula"], items[0]["quality"], flush=True)


if __name__ == "__main__":
    import sys

    selection("--spectrum" in sys.argv)
