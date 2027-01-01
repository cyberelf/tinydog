"""Training-only teacher features and household negative ranking. No evaluation audio."""

import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from context import history, score
from design4 import PARTS
from distill import Student
from layout3 import DEEP, PAST
from narrow import narrow
from prepare import CACHE
from prepare import WORK as T
from train3 import Detector, build

ROOT = Path(__file__).resolve().parents[2]


def weights(version, key):
    lock = json.loads((ROOT / f"dog-esp32-v{version}/results/frozen.json").read_text())[
        "models"
    ][key]
    name = lock["name"] + ".npz"
    p = Path(os.environ["P"]).parent / f"dog-esp32-v{version}" / "models" / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == lock["sha256"][name]
    return p


def baseline():
    net = Detector(DEEP[64], PAST)
    net.load_weights(str(weights(3, "k64")))
    return net


def logits3(net, x, ix):
    net.eval()
    hs = []
    for j in range(0, len(x), 512):
        a = net.encode(x[j : j + 512].astype(mx.float32) / 16)
        mx.eval(a)
        hs.append(a)
    return np.asarray(net.classify(mx.concatenate(hs), mx.array(ix))[0])


def background_ok(base):
    assert base in ("room", "weak")
    sup = json.loads((CACHE / base / "supervision.json").read_bytes())
    return np.array(
        [not (r["original"] or r["broad"] or "Dog" in r["weak"]) for r in sup]
    )


def mine():
    """Rank windows within each training split after excluding dog-tagged clips."""
    net = baseline()
    stats = {}
    for p in PARTS:
        lab = np.load(T / f"{p}_labels.npz")
        ids = lab["ids"]
        hard = np.zeros(len(ids), bool)
        base = p.removesuffix("4000")
        eligible = hard.copy()
        if base in ("room", "weak"):
            # Exclude *entire recordings* with a dog tag or an original/broad interval.
            eligible = background_ok(base)[ids]
            assert not lab["y"][eligible, 0].any()
            x, _y, ix, _ = build([p], PAST)
            z = score(logits3(net, x, ix))
            keep = np.flatnonzero(eligible)
            ranked = keep[np.argsort(-z[keep], kind="stable")]
            hard[ranked[: len(keep) // 8]] = True
        np.save(T / f"{p}_hard.npy", hard)
        stats[p] = {
            "windows": len(ids),
            "eligible": int(eligible.sum()),
            "hard": int(hard.sum()),
            "files": len(np.unique(ids[hard])),
        }
        print(p, stats[p], flush=True)
    (T / "mining.json").write_text(json.dumps(stats, indent=2))


def teacher():
    # Reconstruct the V2 compact floating point network, frozen to its released weights.
    net = Student(256, 64, PAST, 32, "local", 0.3)
    net.load_weights(str(weights(2, "compact")))
    net.eval()
    for p in PARTS:
        narrow(p)
        a = np.load(T / f"{p}_map70.npy", mmap_mode="r")
        ids = np.load(T / f"{p}_labels.npz")["ids"]
        hs = []
        for j in range(0, len(a), 256):
            hs.append(np.asarray(net.encode(mx.array(a[j : j + 256].astype("f")))))
        h = mx.array(np.concatenate(hs))
        idx = mx.array(history(ids, PAST))
        current = h[idx[:, -1]]
        past = h.mean(1)[idx[:, :-1]]
        z = net.head(
            mx.maximum(
                0,
                net.post(net.read(mx.concatenate([current, past], axis=1).flatten(1))),
            )
        )
        assert h.shape == (len(ids), 6, 64) and z.shape == (len(ids), 7)
        np.savez(T / f"{p}_v2.npz", h=np.asarray(h), z=np.asarray(z))
        print(p, h.shape, round(float(h.mean().item()), 4), flush=True)


if __name__ == "__main__":
    mine()
    teacher()
