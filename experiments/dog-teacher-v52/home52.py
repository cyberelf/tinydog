"""Household ablation with nested selection on disjoint recording groups."""

import argparse
import json
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
from aggregate14 import FILE, prior
from agreement28 import reference
from bias36 import bias, design, tags, targets, variants
from chain50 import map_sequence, union
from check35 import scene
from check40 import options
from clean14 import usable
from damage34 import TIMING, consequences, cues
from factor12 import fit, scores, threshold
from factor13 import collect
from groups14 import merge
from learn13 import truth
from learning import report, save
from rank28 import adjust, splits
from record16 import Record
from repeat34 import assigned
from residual41 import correction, panels
from uncertainty19 import run
from verify50 import group_cells

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
CASES = list(
    product(
        ["anchor", "duration_cost", "retrieval"],
        [False, True],
        [False, True],
        [False, True],
    )
)


def label(config):
    gate, *rest = config
    return "_".join(
        [gate]
        + [
            name
            for k, name in zip(rest, ["tracks", "signed", "contrast"], strict=True)
            if k
        ]
    )


class Family:
    def __init__(self):
        self.d, self.e = [cues(p) for p in ("cal", "weak")]
        self.g, self.h = self.d.g, self.e.g
        self.cy, self.wy = [truth(p, "dog") for p in ("cal", "weak")]
        self.y = truth("cal")
        self.audio = tags("cal", self.d), tags("weak", self.e)
        self.fx = FILE + options("w40")["file"][0]
        self.f = np.vstack([collect(p, self.fx) for p in ("cal", "weak")])
        self.x = np.vstack([collect(p, panels(False)["all"]) for p in ("cal", "weak")])
        self.z = {
            k: np.vstack(
                [
                    collect(p, TIMING + (["w39more_tracks"] if k else []))
                    for p in ("cal", "weak")
                ]
            )
            for k in [False, True]
        }
        self.ok = usable("cal"), usable("weak")
        self.std = np.full(len(self.g) + len(self.h), np.nan)
        self.cells = []
        for p, delta in [("cal", 0), ("weak", len(self.g))]:
            for ix, h in group_cells(p):
                a = 0.68 * h - 0.23
                self.std[ix + delta] = 0.18 * union(a[:, :-1], a[:, 1:])
                self.cells.append(ix + delta)
        self.negative = (self.ok[1] & ~self.wy)[self.h]

    def train(self, tr, w):
        positive = tr & self.cy
        use = positive[self.g]
        g, h = self.g, self.h
        y = self.y
        value = np.empty((len(CASES), len(g) + len(h)))
        local = {}
        scale = np.r_[np.full(len(tr), 1.15), np.ones(len(w))]
        selected = np.r_[tr, w]
        coef = fit(
            self.f[selected],
            np.r_[self.cy, self.wy][selected],
            scale[selected],
            prior(self.fx, "clip"),
            0.005,
        )
        retrieval = scores(self.f, coef)
        clips = {"retrieval": (retrieval[: len(tr)][g], retrieval[len(tr) :][h])}
        for track in [False, True]:
            z = self.z[track]
            cfg = TIMING + (["w39more_tracks"] if track else [])
            a = fit(
                z[: len(g)][use],
                y[use],
                np.ones(use.sum()),
                prior(cfg, "window"),
                0.007,
            )
            raw = scores(z, a)
            if not track:
                risk = np.r_[
                    consequences(raw[: len(g)], self.d.st, self.cy & tr, y & tr[g]),
                    consequences(raw[len(g) :], self.e.st, self.wy),
                ]
                for k in ["anchor", "duration_cost"]:
                    clips[k] = scene(
                        "cal", k, self.cy, self.wy, tr, w, risk, self.d, self.e
                    )
            corr = correction(
                raw,
                z,
                self.x,
                np.r_[use, np.zeros(len(h), bool)],
                np.r_[y, np.zeros(len(h), bool)],
                ("direct", 0.035, 1.0, True),
            )[0]
            for signed, q in [(False, raw), (True, raw + corr)]:
                c, b = q[: len(g)], q[len(g) :]
                shift, sw = bias(
                    design(c, self.d, self.audio[0]),
                    design(b, self.e, self.audio[1]),
                    positive,
                    targets(c, self.d, positive, y),
                    variants("cal")["contrast"],
                )
                local[track, signed, False] = c, b
                local[track, signed, True] = c + shift[g], b + sw[h]
        for i, (gate, track, signed, offset) in enumerate(CASES):
            a, b = local[track, signed, offset]
            u, v = clips[gate]
            q = adjust(a, u, False)
            r = adjust(b, v, False)
            cut = threshold(
                q[tr[g]],
                y[tr[g]],
                np.maximum.reduceat(r, self.e.st)[w],
                self.wy[w],
                r[(w & ~self.wy)[h]],
            )
            value[i] = np.r_[q, r] - cut
        return value

    def choose(self, x, tr, w):
        use = tr[self.g]
        negative = (w & ~self.wy)[self.h]
        local = x[:, : len(self.g)][:, use]
        rest = x[:, len(self.g) :]
        peak = np.maximum.reduceat(rest, self.e.st, axis=1)[:, w]
        if not (np.isfinite(local).all() and np.isfinite(peak).all()):
            raise ValueError("missing inner prediction")
        y = self.y[use]
        costs = []
        for t in (-0.1, 0.0, 0.1):
            a = local >= t
            fn = (~a[:, y]).sum(1)
            fp = a[:, ~y].sum(1)
            weak_bad = ((peak >= t) != self.wy[w]).sum(1)
            extra = (rest[:, negative] >= t).sum(1)
            costs.append(
                fn + fp + 0.25 * np.abs(fn - fp) + 1.8 * weak_bad + 0.19 * extra
            )
        losses = np.mean(costs, 0)
        best = int(np.argmin(losses))
        wt = np.exp((losses.min() - losses) / 3)
        return best, wt / wt.sum()

    def cross(self, fc, fw):
        g, h = self.g, self.h

        def train(exclude):
            return (fc >= 0) & ~np.isin(fc, exclude), (fw >= 0) & ~np.isin(fw, exclude)

        def test(i):
            return np.r_[(fc == i)[g], (fw == i)[h]]

        oof = np.full((len(CASES), len(g) + len(h)), np.nan)
        inner = np.full((5, *oof.shape), np.nan)
        for i, j in combinations(range(5), 2):
            z = self.train(*train([i, j]))
            for a, b in [(i, j), (j, i)]:
                m = test(b)
                inner[a][:, m] = z[:, m]
        fixed, soft = np.full((2, oof.shape[1]), np.nan)
        picks = []
        for i in range(5):
            tr, w = train([i])
            if np.isfinite(inner[i][:, test(i)]).any():
                raise ValueError("outer leak")
            k, weights = self.choose(inner[i], tr, w)
            m = test(i)
            v = self.train(tr, w)[:, m]
            oof[:, m] = v
            fixed[m] = v[k]
            soft[m] = weights @ v
            picks.append(label(CASES[k]))
        table = {label(c): z for c, z in zip(CASES, oof, strict=True)}
        table.update(inner_best=fixed, inner_soft=soft, mean=oof.mean(0))
        for k in ["anchor", "inner_soft", "mean", "retrieval_tracks_signed_contrast"]:
            table[k + "_half"] = table[k] + self.std
            z = table[k + "_half"]
            u = np.full_like(z, np.nan)
            for ix in self.cells:
                u[ix] = np.where(
                    map_sequence(np.zeros((len(ix), ix.shape[1] + 1)), z[ix]), 1.0, -1.0
                )
            table[k + "_half_valid"] = u
        out = {}
        estimates = {}
        keep, other = self.ok
        for k, z in table.items():
            q, r = np.split(z, [len(g)])
            if not np.array_equal(np.isfinite(q), keep[g]) or not np.array_equal(
                np.isfinite(r), other[h]
            ):
                raise ValueError("coverage")
            peak = np.maximum.reduceat(r, self.e.st)
            row = {
                "total": report(self.y[keep[g]], q[keep[g]] >= 0),
                "weak": report(self.wy[other], peak[other] >= 0),
                "negative_windows": int((r[self.negative] >= 0).sum()),
            }
            out[k] = row
            estimates[k] = (q, peak)
        return out, estimates, picks


def compute(model):
    info, z, selected = model.cross(*splits("cal")[0])
    if not np.allclose(z["anchor"][0], reference("cal"), atol=1e-6, equal_nan=True):
        raise ValueError("anchor")
    for k, number, file, field in [
        ("anchor_contrast", 36, "cal_bias36", "contrast"),
        ("retrieval", 40, "w40_scores", "file"),
        ("duration_cost", 34, "cal_damage34", "duration_cost"),
        ("anchor_signed", 41, "cal_adjust41", "all_signed"),
        ("anchor_tracks", 39, "more39", "tracks"),
        ("anchor_half", 50, "cal_chain50", "prior"),
    ]:
        paths = [
            ROOT.parent / n / "results" / (file + ".json")
            for n in ("v" + str(number), "dog-teacher-v" + str(number))
        ]
        r = json.loads(next(f for f in paths if f.exists()).read_text())
        a = r.get("results", r)[field]
        row = a.get("oof", a.get("total", a))
        if row != info[k]["total"]:
            raise ValueError((k, row, info[k]))
    save({"results": info, "inner": selected}, RES / "home52.json")
    rec = Record(ROOT)
    for k, row in info.items():
        for p, h, a in [("cal", "total", 0), ("weak", "weak", 1)]:
            rec.put(p, k, z[k][a], ["home52", "results", k, h])
        print(
            k,
            *[row["total"][v] for v in ("tp", "fp", "fn")],
            row["weak"]["fp"],
            row["weak"]["fn"],
            row["negative_windows"],
            flush=True,
        )
    rec.finish()
    run(
        ROOT,
        [
            (p, "anchor", k)
            for p in ("cal", "weak")
            for k in (
                "inner_best",
                "inner_soft",
                "mean",
                "mean_half_valid",
                "retrieval_tracks_signed_contrast",
                "duration_cost_tracks_signed_contrast",
            )
        ],
        "intervals52",
    )


def repeat(model):
    res = []
    for seed in range(5201, 5211):
        fc, fw = merge(assigned("cal", seed), assigned("weak", seed + 100))
        out, _, _ = model.cross(fc, fw)
        compact = {
            k: [
                a["total"]["tp"],
                a["total"]["fp"],
                a["total"]["fn"],
                a["weak"]["fp"],
                a["weak"]["fn"],
                a["negative_windows"],
            ]
            for k, a in out.items()
        }
        res.append({"seed": seed, "counts": compact})
        print(
            seed,
            compact["anchor"],
            compact["inner_soft"],
            compact["mean"],
            time.strftime("%T"),
            flush=True,
        )
    save(res, RES / "repeat52.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", choices=["fit", "repeat"])
    obj = Family()
    for k in ap.parse_args().jobs:
        (compute if k == "fit" else repeat)(obj)
