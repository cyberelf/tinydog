"""Check whether an apparent repeated sound also shares broadband details.
Tests use only waveforms. Filter keeps every evaluation example and flag associations
with contributions to model training for sensitivity analysis, not label correction.
"""

import json
from collections import Counter

import numpy as np
from learning import save
from shared14 import STORE, WINDOW, audio

from domain14 import RES


def confirm(row):
    a, b = tuple(row["a"]), tuple(row["b"])
    lag = row["lag_samples"]
    x = audio(a)[WINDOW:-WINDOW]
    y = audio(b)[WINDOW:-WINDOW]
    start = max(0, lag)
    end = min(len(x), len(y) + lag)
    p = x[start:end]
    q = y[start - lag : end - lag]
    n = (len(p) // 800) * 800
    p = p[:n].reshape(-1, 800)
    q = q[:n].reshape(-1, 800)
    p = p - p.mean(1, keepdims=True)
    q = (q - q.mean(1, keepdims=True)) * np.sign(row["ncc"])

    def score(l, r):
        energy = np.sqrt(np.sum(abs(l) ** 2, 1) * np.sum(abs(r) ** 2, 1))
        agreement = np.sum((l * r.conj()).real, 1) / np.maximum(energy, 1.0e-12)
        return energy, agreement

    en, c = score(p, q)
    flag = (c > 0.7) & (en > 0.001 * en.max())
    spec = [np.fft.rfft(w * np.hanning(800), axis=1) for w in (p, q)]
    edges = [2, 13, 25, 50, 100, 200, 360]
    evidence = []
    for l, r in zip(edges[:-1], edges[1:]):
        e, rho = score(*(s[:, l:r] for s in spec))
        evidence.append(
            (rho > 0.67) & (e > np.maximum(0.0002 * en.max(), 0.001 * en) * 200)
        )
    breadth = sum(np.asarray(evidence, dtype=np.int32))
    bmask = (breadth >= 3) & flag
    j = (int(round(row["left_s"] * 16000)) - start) // 800
    patch = slice(max(0, j - 8), min(j + 8, len(p)))

    def whitened(m):
        v = m[patch][:, 2:]
        return (
            v / (np.mean(np.abs(v) ** 2, 0) + np.mean(np.abs(v) ** 2) * 0.0005) ** 0.5
        )

    u, v = map(whitened, spec)
    white = np.vdot(u, v).real / np.maximum(
        1.0e-12, np.linalg.norm(u) * np.linalg.norm(v)
    )
    t = np.sum(np.abs(spec[0][patch]) ** 2, 0)
    proportion = float(np.sort(t)[-6:].sum() / max(t.sum(), 1.0e-12))
    count = int(bmask.sum())
    broad = bool(
        (count >= 4 and white > 0.53)
        or (count >= 8 and white > 0.37)
        or (white > 0.75 and flag.sum() >= 4)
    )
    return dict(
        broad=broad,
        broad_ms=count * 50,
        same_ms=int(flag.sum()) * 50,
        white=round(float(white), 5),
        concentration=round(proportion, 5),
    )


def assess(key):
    details = json.loads((STORE / (key + ".json")).read_text())
    rows = [r | confirm(r) for r in details]
    out = []
    for part in sorted({r["b"][0] for r in rows}):
        group = [r for r in rows if r["b"][0] == part]
        high = [r for r in group if abs(r["ncc"]) >= 0.9]
        broad = [r for r in group if r["broad"]]
        cases = dict(
            right=part,
            total_pairs=len(group),
            above_90=len(high),
            above_90_files=len({r["b"][1] for r in high}),
            wide_pairs=len(broad),
            wide_left=len({tuple(r["a"]) for r in broad}),
            wide_right=len({r["b"][1] for r in broad}),
            half_second=sum(r["broad_ms"] >= 500 for r in broad),
            narrow=sum(r["concentration"] >= 0.90 for r in high),
            source_counts=dict(Counter(r["a"][0] for r in broad)),
        )
        print(
            part,
            *(
                cases[k]
                for k in [
                    "total_pairs",
                    "above_90_files",
                    "wide_pairs",
                    "wide_left",
                    "wide_right",
                    "half_second",
                    "narrow",
                ]
            ),
            cases["source_counts"],
            flush=True,
        )
        out.append(cases)
    save(rows, STORE / ("support_" + key + ".json"))
    save(out, RES / ("support_" + key + ".json"))


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        assess(key)
