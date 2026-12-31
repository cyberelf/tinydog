"""Audit sealed results, counting each decision once, even for rejected windows."""

import argparse
import csv

import numpy as np
from audio4 import ROOT, SR, R, digest, dump, loadjson
from freeze import blend
from prep import anno, coverage
from support import FRONT, LEVELS, MODES, PARTS, check_frozen, labels, utc
from targets import refs


def get_truth(k, d):
    if k == "cal":
        return {"y": labels(k)}
    y, duration, _ = refs(k)
    t = {"y": y, "duration": duration}
    for cat in ("Speech", "Cat") if k == "fresh" else ("dog_noise",):
        ev = anno(k, (cat,))
        t[cat] = np.array(
            [
                coverage(ev[p.rsplit("/", 1)[-1]], v / SR)[0] > 0
                for p, v in zip(d["paths"], d["offsets"])
            ]
        )
    return t


def choices(d, cfg):
    all_on = np.ones(len(d["groups"]), bool)
    for mode in [*MODES, *[t for t in ("v4", "v5") if t in d]]:
        ctrl = d[mode + "_base"] if mode in MODES else d[mode]
        yield mode, "base", all_on, ctrl
        if mode in MODES:
            net = cfg["networks"][mode]
            yield mode, "tuned", all_on, d[mode] * 32 >= net["tuned"]["cut32"]
        for kind in cfg["gates"]:
            for r in LEVELS if kind in FRONT else [990]:
                keep = d[kind] >= cfg["gates"][kind][str(r)]["cut"]
                yield mode, kind + "_" + str(r), keep, ctrl & keep
                if r != 990:
                    continue
                if mode in MODES and kind in FRONT:
                    for tag, decision in net[kind].items():
                        ok = all_on if tag == "fused_all" else keep
                        z = blend(d[mode], d[kind], decision["alpha32"])
                        yield mode, kind + "_" + tag, ok, ok & (z >= decision["cut32"])
                if mode in ["v4", "v5"] and kind in FRONT:
                    # Chunk-only decisions retain all scores of every executed block.
                    active = np.bincount(d["chunk"], weights=keep) > 0
                    execute = active[d["chunk"]]
                    yield mode, kind + "_block", execute, ctrl & execute


def estimate(y, p):
    tp = int((p & y).sum())
    n = int(p.sum())
    a = int(y.sum())
    return {
        "tp": tp,
        "fp": n - tp,
        "fn": a - tp,
        "tn": len(y) - n - a + tp,
        "precision": tp / max(1, n),
        "recall": tp / a,
        "f1": 2 * tp / (a + n),
        "accuracy": 1 - (a + n - 2 * tp) / len(y),
    }


def intervals(d, t, ps, mode_ids):
    y = t["y"]
    _, ix = np.unique(d["groups"], return_inverse=True)
    n = ix.max() + 1

    def counts(q):
        return np.bincount(ix, weights=q, minlength=n)

    cnt = np.stack(
        [counts(np.ones_like(y)), counts(y)]
        + [counts(p) for p in ps]
        + [counts(p & y) for p in ps],
        axis=1,
    )
    draw = np.random.default_rng(198701).multinomial(n, np.ones(n) / n, size=4000)
    z = draw @ cnt
    a = z[:, 1:2]
    m = z[:, 2 : 2 + len(ps)]
    tp = z[:, 2 + len(ps) :]
    vec = np.stack(
        [tp / np.maximum(1, m), tp / np.maximum(1, a), 2 * tp / np.maximum(1, m + a)],
        axis=2,
    )

    def interval(rows, i):
        return {
            name: [float(x) for x in rows[:, i, j]]
            for j, name in enumerate(("precision", "recall", "f1"))
        }

    ci = np.quantile(vec, [0.025, 0.975], axis=0)
    delta = np.quantile(vec - vec[:, mode_ids, :], [0.025, 0.975], axis=0)
    return [(interval(ci, i), interval(delta, i)) for i in range(len(ps))]


def measure(d, t, cfg, k, save):
    y = t["y"]
    rows = list(choices(d, cfg))
    ref = {mode: i for i, (mode, name, keep, p) in enumerate(rows) if name == "base"}
    gs = {}
    metrics = {}
    show = {
        "path": d["paths"],
        "group": d["groups"],
        "start_s": d["offsets"] / SR,
        "dog": y.astype(int),
    }
    for kind in cfg["gates"]:
        gs[kind] = {}
        for r in LEVELS:
            cut = cfg["gates"][kind][str(r)]["cut"]
            mask = d[kind] >= cut
            ds = estimate(y, mask)
            ds.update(
                cut=cut,
                skip=float(1 - mask.mean()),
                skipped=int((~mask).sum()),
                rejected_positive=int((~mask & y).sum()),
            )
            if k in ["valid", "cal"]:
                prev = cfg["gates"][kind][str(r)][k]
                assert prev["recall"] == ds["recall"] and prev["skip"] == ds["skip"]
            if "duration" in t:
                short = y & (t["duration"] <= 0.10000001)
                ds["short_windows"] = int(short.sum())
                ds["short_blocked"] = int((short & ~mask).sum())
            gs[kind][str(r)] = ds
        show[kind + "_score"] = d[kind]
        show[kind + "_pass"] = (d[kind] >= gs[kind]["990"]["cut"]).astype(int)
    cis = intervals(d, t, [p for *_, p in rows], [ref[m] for m, *_ in rows])
    for (mode, name, keep, p), (ci, delta_ci) in zip(rows, cis):
        assert (keep | ~p).all()
        base = rows[ref[mode]][3]
        if mode in MODES:
            n = len(y)
            calls = int(keep.sum())
        else:
            used = np.bincount(d["chunk"], weights=keep) > 0
            n = len(used)
            calls = int(used.sum())
        rec = estimate(y, p)
        rec.update(
            calls=calls,
            full_calls=n,
            saved=n - calls,
            skip=(n - calls) / n,
            ci95=ci,
            vs_base_ci95=delta_ci,
            added_tp=int((~base & p & y).sum()),
            lost_tp=int((base & ~p & y).sum()),
            added_fp=int((~base & p & ~y).sum()),
            removed_fp=int((base & ~p & ~y).sum()),
        )
        if name != "base":
            a = metrics[mode]["base"]
            rec["vs_base"] = {u: rec[u] - a[u] for u in ["precision", "recall", "f1"]}
        if "duration" in t:
            short = y & (t["duration"] <= 0.10000001)
            rec["short"] = {"n": int(short.sum()), "tp": int((p & short).sum())}
        for key in ("Speech", "Cat"):
            if key in t:
                rec[key] = {
                    "n": int((~y & t[key]).sum()),
                    "fp": int((p & ~y & t[key]).sum()),
                }
        metrics.setdefault(mode, {})[name] = rec
        if name in [
            "base",
            "mel_990",
            "raw_990",
            "mel_fused",
            "mel_fused_all",
            "raw_fused",
        ]:
            show[mode + "_" + name] = p.astype(int)
        if name == "base" and mode in MODES:
            show[mode + "_score"] = d[mode]
        if name in ["mel_990", "raw_990"] and mode in MODES:
            assert (
                calls
                == loadjson(R / "predictions.json")["entries"][k][
                    "measured_invocations"
                ][mode][name[:-4]]
            )
    if save:
        with open(R / (k + "_windows.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(show)
            wr.writerows(zip(*show.values()))
    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "groups": len(set(d["groups"])),
        "files": len(set(d["paths"])),
        "gates": gs,
        "networks": metrics,
    }


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    check = args.parse_args().check
    cfg = check_frozen()
    seal = loadjson(R / "predictions.json")
    assert (
        seal["selection"] == digest(ROOT / "selection.json")
        and seal["sealed_utc"] >= cfg["frozen_utc"]
    )
    result = {}
    if not check:
        assert not (R / "graded.json").exists()
    for k in PARTS:
        p = R / (k + "_scores.npz")
        path = R / (k + "_truth.npz")
        assert digest(p) == seal["entries"][k]["sha256"]
        d = dict(np.load(p))
        if check:
            t = dict(np.load(path))
        else:
            t = get_truth(k, d)
            np.savez_compressed(path, **t)
        result[k] = measure(d, t, cfg, k, not check)
        print(
            k,
            "rows",
            len(t["y"]),
            "positive",
            int(t["y"].sum()),
            "paired bootstrap OK",
            flush=True,
        )
    if check:
        assert result == loadjson(R / "metrics.json")
        for f, h in loadjson(R / "graded.json")["hashes"].items():
            assert digest(R / f) == h
        print("All metrics identical")
    else:
        dump(R / "metrics.json", result, True)
        items = [
            R / "metrics.json",
            R / "predictions.json",
            *sorted(R.glob("*_truth.npz")),
            *sorted(R.glob("*_windows.csv")),
        ]
        dump(
            R / "graded.json",
            {"graded_utc": utc(), "hashes": {p.name: digest(p) for p in items}},
            True,
        )


if __name__ == "__main__":
    main()
