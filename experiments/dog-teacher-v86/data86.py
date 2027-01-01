"""Build a common home verifier from independent pre-decision acoustic features."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aggregate14 import FILE, fold_data
from cache11 import CACHE
from clean14 import usable
from count72 import RES as R72
from factor13 import collect
from fit12 import boundaries
from groups14 import PATH as GROUPS
from learn13 import truth
from lock72 import TAG
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("local86")
TIME = ["w14_all", "w14_rm", "w14_near", "w14_event", "w14_aux", "w39more_tracks"]
PARTS = ("cal", "weak", "history")


def acoustic(p):
    g, s = boundaries(p)
    n = np.bincount(g)

    def load(k):
        return np.load(CACHE / p / (k + ".npy"), mmap_mode="r").astype("f")

    scene = collect(p, FILE).astype("f")
    loc = collect(p, TIME).astype("f")
    cue = loc.mean(1)
    first = np.maximum.reduceat(cue, s)
    attn = np.exp(0.88 * (cue - first[g]))
    attn /= np.add.reduceat(attn, s)[g]

    def summarize(x):
        if len(x) != len(g):
            raise ValueError("order")
        a = x.reshape(len(x), -1)
        mean = np.add.reduceat(a, s, axis=0) / n[:, None]
        peak = np.maximum.reduceat(a, s, axis=0)
        focus = np.add.reduceat(a * attn[:, None], s, axis=0)
        return np.column_stack([mean, peak, focus]).astype("f")

    support = np.column_stack(
        [np.add.reduceat(expit(cue - j), s) for j in [-2.0, 0.0, 2.0]]
    )
    output = {
        "short": np.column_stack([scene, summarize(loc), support]),
        "tags": np.column_stack(
            [
                load("scene12"),
                load("cedscene12"),
                load("eat13_scene"),
                load("aves13_scene"),
            ]
        ),
        "other": np.column_stack(
            [
                summarize(np.log(0.002 + load("yam"))),
                summarize(np.column_stack([load(k) for k in ("atst", "passt")])),
            ]
        ),
        "embedding": summarize(load("yam_emb")),
    }
    if any(len(x) != len(n) or not np.isfinite(x).all() for x in output.values()):
        raise ValueError("features")
    return output


@dataclass
class Dev:
    title: str
    label: np.ndarray
    y: np.ndarray | None
    file: np.ndarray
    group: np.ndarray
    fold: np.ndarray
    mask: np.ndarray
    base: np.ndarray


def home():
    # Keep the actual original V68 development folds including linked cal/weak recordings.
    fc, fw = fold_data()[-2:]
    group = {"cal": np.arange(len(fc)), "weak": np.arange(len(fw)) + len(fc)}
    for pairs in json.loads(GROUPS.read_text())["pairs"]:
        head, i = pairs[0]
        for p, j in pairs:
            group[p][j] = group[head][i]
    for p, fold in [("cal", fc), ("weak", fw)]:
        active = usable(p)
        g, st = boundaries(p)
        keep = active[g]
        z = np.load("change73/oof_" + p + ".npy")
        if not np.array_equal(active, fold >= 0) or not np.array_equal(
            np.isfinite(z), keep
        ):
            raise ValueError("bad split")
        y = None if p == "weak" else truth(p)[keep]
        yield Dev(
            p,
            truth(p, "dog")[active],
            y,
            np.unique(g[keep], return_inverse=True)[1],
            group[p][active],
            fold[active],
            active,
            z[keep],
        )
    # History is already screened against every other source, including evaluation labels' audio.
    rows = json.loads((R72 / "anonymous72.json").read_text())
    active = np.array([r["keep"] for r in rows])
    rr = [r for r in rows if r["keep"]]
    label = np.array(["1" in r["truth"] for r in rr])
    y = np.array([s == "1" for r in rr for s in r["truth"]])
    g = np.repeat(np.arange(len(rr)), [len(r["truth"]) for r in rr])
    ids, inv = np.unique([r["group"] for r in rr], return_inverse=True)
    target = np.bincount(inv, weights=label) > 0
    a = np.full(len(ids), -1)
    for j, (_, te) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=7801).split(ids, target)
    ):
        a[te] = j
    with np.load("local78/margins78.npz") as f:
        z = f["a_balance"]
    yield Dev("history", label, y, g, inv + len(fc) + len(fw), a[inv], active, z)


def get():
    d = list(home())
    for q in d:
        if q.y is not None and not np.array_equal(
            q.label, np.bincount(q.file, weights=q.y) > 0
        ):
            raise ValueError("label")
        if len(q.file) != len(q.base) or not np.isfinite(q.base).all():
            raise ValueError("base")
    group = np.concatenate([q.group for q in d])
    folds = np.concatenate([q.fold for q in d])
    for j in range(5):
        if np.intersect1d(group[folds == j], group[folds != j]).size:
            raise ValueError("shared group")
    return d


def load(d):
    out = {}
    for a in d:
        folder = TAG if a.title == "history" else a.title
        for key, x in acoustic(folder).items():
            out.setdefault(key, []).append(x[a.mask])
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    dev = get()
    for d in dev:
        print(
            d.title,
            len(d.label),
            int(d.label.sum()),
            len(d.file),
            np.bincount(d.fold),
            flush=True,
        )
    out = load(dev)
    print({k: v.shape for k, v in out.items()}, flush=True)
    STORE.mkdir(exist_ok=True)
    np.savez(STORE / "features.npz", **out)
