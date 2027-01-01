"""One recording per forward pass. Keep outputs at 40 ms and internal features at 100 ms."""

import argparse
import hashlib
import json
import time

import mlx.core as mx
import numpy as np
from asset93 import RES, WEIGHTS, check
from audio93 import prepared
from cache11 import CACHE, index, waves
from prompts93 import PROMPTS
from proof93 import LOCAL, TAPS, network, queries


def group_mean(x, ns):
    if len(x) != (ns + 639) // 640:
        raise ValueError("frame count")
    # Every two 100 ms cells share the middle 40 ms frame. Keep partial tails.
    left = np.arange(0, ns, 1600)
    ids = left[:, None] // 640 + np.arange(3)
    weight = np.minimum(
        (ids + 1) * 640, np.minimum(left[:, None] + 1600, ns)
    ) - np.maximum(left[:, None], ids * 640)
    weight = weight.clip(0).astype("f")
    if not np.array_equal(weight.sum(1), np.minimum(1600, ns - left)):
        raise ValueError("coverage")
    weight /= weight.sum(1)[:, None]
    return np.einsum("ab,abc->ac", weight, x[np.minimum(ids, len(x) - 1)])


def layout93(part):
    n = np.asarray([a[1] for a in index(part)["files"]], dtype=np.int64)
    if (n <= 0).any() or not len(n):
        raise ValueError("duration")
    f = np.r_[0, ((n + 639) // 640).cumsum()]
    h = np.r_[0, ((n + 1599) // 1600).cumsum()]
    return n, f, h


def shapes(p):
    _, f, h = layout93(p)
    return {
        "out": (int(f[-1]), 1024),
        "logit": (int(f[-1]), len(PROMPTS)),
        "tap": (int(h[-1]), len(TAPS), 1792),
    }


def select():
    v = json.loads((RES / "proof93.json").read_text())
    choice = v["selected"]
    if (
        not choice
        or v["checkpoint"] != WEIGHTS[-1]
        or not all(
            len(v[key]) == 4 and all(r["passed"] for r in v[key])
            for key in ("full", choice)
        )
    ):
        raise ValueError("unverified")
    return choice


def spec(part, mode):
    root = CACHE / part
    return {
        "mode": mode,
        "sha": WEIGHTS[-1],
        "manifest": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "prompts": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
        "taps": list(TAPS),
    }


def read93(part, view):
    source = LOCAL / part
    meta = json.loads((source / "done.json").read_text())
    if meta != spec(part, select()):
        raise ValueError("input mismatch")
    x = np.load(source / (view + ".npy"), mmap_mode="r")
    if x.shape != shapes(part)[view] or x.dtype != ("f" if view == "logit" else "f2"):
        raise ValueError("cache format")
    return x


def run(p, model, mode, text):
    n, f, h = layout93(p)
    mat, a, b = text
    source = LOCAL / p
    source.mkdir(exist_ok=True, parents=True)
    meta = spec(p, mode)
    marker = source / "progress.json"
    done = source / "done.json"
    shape = shapes(p)
    if done.exists():
        for k in shape:
            read93(p, k)
        return
    start = 0
    if marker.exists():
        checkpoint = json.loads(marker.read_text())
        if checkpoint["spec"] != meta:
            raise ValueError("cache metadata mismatch")
        start = checkpoint["count"]
    m = {
        k: np.lib.format.open_memmap(
            source / (k + ".npy"),
            mode="r+" if start else "w+",
            dtype="f" if k == "logit" else "f2",
            shape=sh,
        )
        for k, sh in shape.items()
    }
    for k, u in m.items():
        if u.shape != shape[k]:
            raise ValueError("resume shape")
    start_t = time.time()
    last = start
    print("extract", p, len(n), start, mode, time.strftime("%T"), flush=True)
    total = 0
    for j, (_, wav) in enumerate(waves(p)):
        total += 1
        if j < start:
            continue
        if len(wav) != n[j]:
            raise ValueError("duration mismatch")
        prepared_wave = prepared(wav)[None, :]
        if prepared_wave.shape[1] > 9999 * 1920:
            raise ValueError("clip exceeds checkpoint context")
        y, states = model.run(prepared_wave, TAPS)
        output = y[0]
        v = output @ mat.T * a + b
        z = np.stack([group_mean(states[k][0], len(wav)) for k in TAPS], axis=1)
        if any(
            not np.isfinite(u).all() or np.max(abs(u)) > 64000 for u in (output, z, v)
        ):
            raise ValueError("encoder overflow")
        fa, fb = f[j : j + 2]
        ha, hb = h[j : j + 2]
        m["out"][fa:fb] = output
        m["logit"][fa:fb] = v
        m["tap"][ha:hb] = z
        del y, states, output, v, z
        if j + 1 - last >= 32 or j + 1 == len(n) or j == start:
            for u in m.values():
                u.flush()
            marker.with_suffix(".tmp").write_text(
                json.dumps({"count": j + 1, "spec": meta})
            )
            marker.with_suffix(".tmp").replace(marker)
            last = j + 1
            print(
                p,
                last,
                len(n),
                round(time.time() - start_t, 2),
                round(mx.get_peak_memory() / 1.0e9, 2),
                time.strftime("%T"),
                flush=True,
            )
    if total != len(n):
        raise ValueError("cache coverage")
    done.write_text(json.dumps(meta))
    marker.unlink(missing_ok=True)
    for k in m:
        read93(p, k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    args = ap.parse_args()
    selected = select()
    mx.set_cache_limit(384 * 1024**2)
    enc = network(check(), selected)
    text = queries()
    for name in args.parts:
        if name not in (
            "strong",
            "room",
            "valid",
            "cal",
            "weak",
            "anonymous72",
            "extra",
            "animal",
            "sounds90",
            "species62",
            "animaldev",
        ):
            raise ValueError("development only")
        run(name, enc, selected, text)
