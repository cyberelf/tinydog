"""Strict historical subset as development data only, after the locked repeat."""

import json
from dataclasses import dataclass

import numpy as np
from boundary78 import PRIVATE, RES
from count72 import RES as BACK
from count72 import check, numbers
from sklearn.model_selection import StratifiedKFold


@dataclass
class View:
    keep: np.ndarray
    file: np.ndarray
    group: np.ndarray
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def splits(self, seed, nfold=5):
        keys, inv = np.unique(self.group, return_inverse=True)
        # Split whole groups and approximately balance the number of groups with any dog sound.
        label = np.bincount(inv, weights=self.y) > 0
        split = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=seed)
        count = np.zeros(len(inv), int)
        for x, t in split.split(keys, label):
            seen = np.isin(inv, x)
            test = np.isin(inv, t)
            if not (seen == ~test).all() or set(self.group[seen]) & set(
                self.group[test]
            ):
                raise ValueError("source")
            count += test
            yield seen, test
        if not np.all(count == 1):
            raise ValueError("out of fold")


def fetch():
    import run67
    import run68
    from fit12 import boundaries
    from grade72 import unseal
    from lock72 import SCORES, TAG

    check()
    rows = json.loads((BACK / "anonymous72.json").read_text())
    pred = unseal()
    g, st = boundaries(TAG)
    assert np.array_equal(np.bincount(g), [len(r["truth"]) for r in rows])
    keep = np.array([r["keep"] for r in rows])[g]
    group = np.array([r["group"] for r in rows])[g]
    y = np.array([z == "1" for r in rows for z in r["truth"]])
    with np.load(SCORES) as f:
        a, b = f["home67"], f["home68"]
    for z, k, head in [(a, "home67", run67), (b, "home68", run68)]:
        assert np.array_equal(pred[k], z >= 0)
        assert np.array_equal(pred[k], [w == "1" for r in rows for w in r[k]])
        np.testing.assert_allclose(head.classify(TAG, "home"), z, rtol=0, atol=1e-7)
    assert (
        keep.sum() == 12556 and y[keep].sum() == 1069 and len(np.unique(g[keep])) == 666
    )
    return View(keep, g[keep], group[keep], y[keep], a[keep], b[keep])


def metric(y, z):
    if y.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("shape")
    h = z >= 0
    return numbers(
        int((y & h).sum()),
        int((~y & h).sum()),
        int((y & ~h).sum()),
        int((~y & ~h).sum()),
    )


def log(name, m):
    print(
        name,
        *[m[k] for k in ("tp", "fp", "fn")],
        "P %.3f R %.3f F %.3f"
        % (100 * m["precision"], 100 * m["recall"], 100 * m["f1"]),
        m["passed"],
        flush=True,
    )


def write(dest, obj):
    dest.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def group_ci(d, base, trial, draws=20000):
    _, g = np.unique(d.group, return_inverse=True)

    def stats(x):
        h = x >= 0
        y = d.y
        return np.stack(
            [np.bincount(g, weights=f) for f in (y & h, ~y & h, y & ~h)], axis=-1
        ).astype("i")

    arr = np.stack([stats(base), stats(trial)], axis=1)

    def scores(x):
        tp, fp, fn = np.moveaxis(x, -1, 0)
        return np.stack(
            [
                tp / np.maximum(1, tp + fp),
                tp / np.maximum(1, tp + fn),
                2 * tp / np.maximum(1, 2 * tp + fp + fn),
            ],
            axis=-1,
        )

    obs = scores(arr.sum(0))
    n = len(arr)
    rng = np.random.default_rng(7878)
    samples = np.concatenate(
        [
            scores(arr[rng.integers(n, size=(min(draws - i, 128), n))].sum(1))
            for i in range(0, draws, 128)
        ]
    )
    out = dict(seed=7878, draws=draws, groups=n)
    for name, point, boot in [
        ("absolute", obs[1], samples[:, 1]),
        ("vs_base", obs[1] - obs[0], samples[:, 1] - samples[:, 0]),
    ]:
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        out[name] = {
            k: dict(value=float(p), low=float(v), high=float(w))
            for k, p, v, w in zip(
                ["precision", "recall", "f1"], point, lo, hi, strict=True
            )
        }
    return out


def archive(d, versions, version, dest=RES, local=PRIVATE):
    local.mkdir(exist_ok=True)
    np.savez(local / f"margins{version}.npz", **versions)
    rows = []
    for key in np.unique(d.file):
        ids = d.file == key
        rows.append(
            {
                k: "".join("1" if b else "0" for b in z[ids] >= 0)
                for k, z in versions.items()
            }
        )
    assert all(np.isfinite(x).all() for x in versions.values())
    write(dest / f"decisions{version}.json", rows)
