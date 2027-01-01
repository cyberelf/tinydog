"""Test structural constraints without using the reference at inference time."""

from pathlib import Path

import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from agreement28 import reference
from cache11 import CACHE, index
from chain50 import impossible, map_sequence, posterior, union
from clean14 import usable
from fit12 import boundaries
from halfgrid import counts
from learn13 import truth
from learning import report, save
from record16 import Record
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def baseline():
    bank = {}
    evaluate(FILE, TIME + TIMES["full"], fold_data(), capture=bank)
    z, w, _ = bank["conditional_bounded"]
    if not np.allclose(z, reference("cal"), equal_nan=True):
        raise ValueError("reference")
    return {"cal": z, "weak": w, "valid": reference("valid")}


def group_cells(p):
    g, st = boundaries(p)
    n = counts(index(p)["files"])
    if not np.array_equal(n - 1, np.bincount(g)):
        raise ValueError(p)
    prefix = "b21_" if p == "valid" else "w21_"
    src = np.stack(
        [
            np.load(CACHE / p / (prefix + k + "1_cells.npy"))
            for k in ("full", "near", "edge", "inside")
        ],
        1,
    )
    if src.shape != (n.sum(), 4) or not np.isfinite(src).all():
        raise ValueError("cells")
    h = src.clip(-6, 6).mean(1)
    ht = n.cumsum() - n
    for width in np.unique(n):
        j = (n == width) & usable(p)
        if not j.any():
            continue
        ix = st[j, None] + np.arange(width - 1)
        cells = ht[j, None] + np.arange(width)
        yield ix, h[cells]


def compare(h, z):
    centered = np.full_like(h, -np.log(1 + np.sqrt(2)))
    half = 0.68 * h - 0.23
    q = union(half[:, :-1], half[:, 1:])
    shape = posterior(centered, z) - z
    full = posterior(half, 0.7 * z) - 0.7 * z
    residual = posterior(half, z - 0.55 * q) - (z - 0.55 * q) - q
    yield "anchor", z
    yield "feasible", np.where(map_sequence(0 * h, z), 1.0, -1.0)
    yield "map_prior", np.where(map_sequence(0.25 * half, z), 1.0, -1.0)
    yield "shape", z + 0.32 * shape
    yield "prior", z + 0.18 * q
    yield "evidence", z + 0.15 * full
    yield "context", z + 0.36 * (full - q)
    yield "innovation", z + 0.3 * residual
    yield "innovation_full", z + residual


def compute(p, ref):
    out = {}
    ok = usable(p)
    g, st = boundaries(p)
    y = truth(p) if p != "weak" else None
    counts = {}
    edge = {}
    for ix, h in group_cells(p):
        if y is not None and impossible(y[ix]):
            raise ValueError("impossible target")
        for k, z in compare(h, ref[ix]):
            if k not in out:
                out[k] = np.full_like(ref, np.nan)
                counts[k] = 0
                edge[k] = 0
            out[k][ix] = z
            flag = z >= 0
            counts[k] += int(impossible(flag))
            first = flag[:, 0]
            endpoint = (
                first
                if flag.shape[1] == 1
                else ((first & ~flag[:, 1]) | (flag[:, -1] & ~flag[:, -2]))
            )
            edge[k] += int(endpoint.sum())
    if counts["feasible"] or counts["map_prior"]:
        raise ValueError("impossible decoding")
    info = {}
    records = {}
    for k, z in out.items():
        if not np.array_equal(np.isfinite(z), ok[g]):
            raise ValueError("coverage")
        clip = np.maximum.reduceat(z, st)
        u = truth(p, "dog")
        row = {
            "recordings": report(u[ok], clip[ok] >= 0),
            "interior_singletons": counts[k],
            "edge_files": edge[k],
        }
        if y is not None:
            row["total"] = report(y[ok[g]], z[ok[g]] >= 0)
            records[k] = z
        else:
            row["negative_windows"] = int(((ok & ~u)[g] & (z >= 0)).sum())
            records[k] = clip
        info[k] = row
        r = row.get("total", row["recordings"])
        print(
            p,
            k,
            *(r[q] for q in ("tp", "fp", "fn")),
            counts[k],
            edge[k],
            row.get("negative_windows", ""),
            flush=True,
        )
    return info, records


def run_all():
    rec = Record(ROOT)
    todo = []
    for p, z in baseline().items():
        name = p + "_chain50"
        info, scores = compute(p, z)
        save(info, RES / (name + ".json"))
        for k, value in scores.items():
            rec.put(p, k, value, [name, k, "recordings" if p == "weak" else "total"])
            if p != "weak" and k != "anchor":
                todo.append((p, "anchor", k))
    rec.finish()
    run(ROOT, todo, "intervals50")


if __name__ == "__main__":
    run_all()
