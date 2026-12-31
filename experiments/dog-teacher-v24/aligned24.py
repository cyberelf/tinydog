"""Measure short-query sensitivity at verified offsets. All controls are excluded."""

import argparse
import io
import json
import tarfile
from collections import defaultdict

import brief24
import numpy as np
import offset24
import soundfile as sf
import torch
from assets24 import RES, STORE, checked
from cache11 import waves
from family24 import WIDTH, confirm, repr32
from learning import save


def centers():
    by = defaultdict(set)
    for r in json.loads((STORE / "family24.json").read_text()):
        by[r["name"]].add((r["p"], r["ref"]))
    refs = set.union(*by.values())
    bank = {}
    for p in ["valid", "test"]:
        for i, (_, x) in enumerate(waves(p)):
            if (p, i) in refs:
                bank[(p, i)] = (*repr32(x), np.pad(x.astype("d"), (WIDTH, WIDTH)))
    out = []
    expected = {}
    with tarfile.open(checked("sequences"), "r|") as tar:
        for f in tar:
            name = f.name.removeprefix("./")
            if name not in by:
                continue
            if not f.isfile() or f.size > 8_000_000:
                raise ValueError("archive")
            x, sr = sf.read(io.BytesIO(tar.extractfile(f).read()), dtype="float32")
            if sr != 16000 or x.ndim != 1:
                raise ValueError("signal")
            t, v = repr32(x)
            possible = []
            for p, i in sorted(by[name]):
                u, w, snd = bank[(p, i)]
                d = v @ w.T
                for j, k in zip(*np.nonzero(d >= 0.824)):
                    score = confirm(x, t[j], snd, u[k])
                    if score is not None:
                        possible.append((abs(score), int(t[j]), p, i, int(u[k])))
            if not possible:
                raise ValueError("unable to reproduce match")
            rho, center, p, i, y = max(possible)
            # Center 192 ms in the 320 ms match. The 64/128/256 ms cuts
            # are separate stress tests on precisely the same offset.
            for n in (1024, 2048, 3072, 4096):
                label = (name, n)
                out.append((label, x[center - n // 2 : center + n // 2], True))
                expected[label] = (p, i)
    if len(out) != 4 * len(by):
        raise ValueError("missing sample")
    return out, expected


def run(device):
    data, expected = centers()

    def keys(items):
        return {r["name"] for r in items if expected[r["name"]] == (r["p"], r["ref"])}

    first = keys(brief24.search(device, data))
    second = keys(offset24.search(device, data))
    result = {}
    for n in (1024, 2048, 3072, 4096):
        chosen = {k for k in expected if k[1] == n}
        result[str(n // 16)] = dict(
            queries=len(chosen),
            spectral=len(first & chosen),
            dense=len(second & chosen),
            either=len((first | second) & chosen),
        )
    print(result, flush=True)
    save(result, RES / "aligned24.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    run(ap.parse_args().device)
