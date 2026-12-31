"""Training label composition and potential disagreements. No test labels are read."""

import numpy as np
from clean14 import usable
from fit12 import boundaries
from learn13 import refs
from pathlib import Path
from learning import save
from targets import wins
from cache11 import index

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TRAIN = ("room", "extra", "animal", "background")
KEYS = ("broad", "original", "bark", "rough", "pant", "speech", "cat")


def flags(p):
    if p not in TRAIN + ("cal",):
        raise ValueError(p)
    files = index(p)["files"]
    rec = refs(p)
    f = {
        k: np.concatenate([wins(t[k], u[1]) for t, u in zip(rec, files, strict=True)])
        for k in KEYS
    }
    f["typed"] = f["bark"] | f["rough"] | f["pant"]
    f["generic"] = f["broad"] & ~f["typed"]
    f["added"] = f["broad"] & ~f["original"]
    f["related"] = f["broad"] & f["speech"]
    return f


def profile():
    out = {}
    for p in (*TRAIN, "cal"):
        g, st = boundaries(p)
        use = usable(p)[g]
        chunk = {}
        f = flags(p)
        for k, u in f.items():
            t = u & use
            chunk[k] = dict(
                recordings=int(np.maximum.reduceat(t, st).sum()), windows=int(t.sum())
            )
        print(
            p,
            int(use.sum()),
            *[k + "=" + str(d["windows"]) for k, d in chunk.items()],
            flush=True,
        )
        out[p] = chunk
    save(out, RES / "distribution17.json")


if __name__ == "__main__":
    profile()
