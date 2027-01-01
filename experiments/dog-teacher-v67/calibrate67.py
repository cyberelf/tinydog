"""Use half, three quarters or all of the remaining folds to calibrate a detector."""

import argparse
from itertools import combinations

import numpy as np
from aggregate14 import FILE, TIME, TIMES, prior
from agreement28 import reference
from clean14 import usable
from damage34 import VSCENE
from factor12 import fit, scores
from factor12 import threshold as homecut
from factor13 import collect
from fit12 import boundaries
from gated15 import REFERENCE
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust, splits
from record16 import Record
from run67 import MODELS, RES, ROOT, classify
from switch18 import styles
from uncertainty19 import run
from voicegate13 import matrix


def inputs(p, voice):
    if voice:
        names = VSCENE, [REFERENCE, REFERENCE + ["b18_chain"]]
        scene = matrix(p, names[0])
        local = [matrix(p, k) for k in names[1]]
    else:
        names = FILE, [TIME + TIMES["full"]]
        scene = collect(p, names[0])
        local = [collect(p, k) for k in names[1]]
    return names, scene, local


def score(clip, local, g, weights, voice):
    f = scores(clip, weights["f"])[g]
    return np.stack(
        [
            adjust(scores(x, w), f, voice) - cut
            for x, (w, cut) in zip(local, weights["temporal"], strict=True)
        ]
    )


def combine(raw, voice, g, st):
    return styles(*raw, g, st)["confirmed"] if voice else raw[0]


def mix(v):
    anchor = v[0][0]
    less = np.mean(v[1], axis=0)
    half = np.mean(v[2], axis=0)
    yield "anchor", anchor
    yield "smaller", less
    yield "half", half
    yield "blend", (anchor + less + half) / 3.0
    yield "median", np.median(v[0] + v[1] + v[2], axis=0)
    yield "vote", np.mean([np.tanh(z) for z in v[0] + v[1] + v[2]], axis=0)


class Training:
    def __init__(self, p):
        self.p = p
        self.voice = p == "valid"
        self.g, self.st = boundaries(p)
        self.labels = truth(p)
        self.cy = truth(p, "dog")
        self.names, self.a, self.b = inputs(p, self.voice)
        if not self.voice:
            self.h, self.ss = boundaries("weak")
            self.wy = truth("weak", "dog")
            _, self.aw, self.bw = inputs("weak", False)

    def train(self, c, w):
        names, cols = self.names
        m = c[self.g]
        y = self.labels
        v = self.voice
        if v:
            f = fit(
                self.a[c],
                self.cy[c],
                np.ones(c.sum()),
                np.ones(len(names)) / len(names),
                0.012,
            )
        else:
            x = np.vstack([self.a[c], self.aw[w]])
            target = np.r_[self.cy[c], self.wy[w]]
            scale = np.r_[np.full(c.sum(), 1.15), np.ones(w.sum())]
            f = fit(x, target, scale, prior(names, "clip"), 0.005)
        z = scores(self.a, f)[self.g]
        output = []
        for j, (x, keys) in enumerate(zip(self.b, cols, strict=True)):
            if v:
                b = fit(
                    x[m],
                    y[m],
                    self.cy[self.g[m]].astype("d"),
                    np.ones(len(keys)) / len(keys),
                    0.006,
                )
            else:
                use = m & self.cy[self.g]
                b = fit(
                    x[use], y[use], np.ones(use.sum()), prior(keys, "window"), 0.007
                )
            a = adjust(scores(x, b), z, v)
            if v:
                cut = threshold(a[m], y[m])[0]
            else:
                h = adjust(scores(self.bw[j], b), scores(self.aw, f)[self.h], False)
                cut = homecut(
                    a[m],
                    y[m],
                    np.maximum.reduceat(h, self.ss)[w],
                    self.wy[w],
                    h[(w & ~self.wy)[self.h]],
                )
            output.append((b.tolist(), float(cut)))
        return dict(f=f.tolist(), temporal=output)

    def raw(self, param):
        r = score(self.a, self.b, self.g, param, self.voice)
        if self.voice:
            return r
        return np.column_stack([r, score(self.aw, self.bw, self.h, param, False)])

    def cross(self, fc, fw):
        out = {}
        target = fc[self.g] if self.voice else np.r_[fc[self.g], fw[self.h]]
        future = {1: [], 2: []}
        for depth in (1, 2, 3):
            predictions = {}
            for ex in combinations(range(5), depth):
                tr = (fc >= 0) & ~np.isin(fc, ex)
                w = None if self.voice else ((fw >= 0) & ~np.isin(fw, ex))
                fit = self.train(tr, w)
                predictions[ex] = self.raw(fit)
                if depth < 3:
                    future[depth].append(fit)
            for held in range(5):
                mask = target == held
                out.setdefault(held, []).append(
                    [z[:, mask] for ex, z in predictions.items() if held in ex]
                )
        final = {}
        for held, cur in out.items():
            for key, z in mix(cur):
                a = final.setdefault(key, np.full((len(z), len(target)), np.nan))
                a[:, target == held] = z
        for a in final.values():
            if not np.array_equal(
                np.isfinite(a), np.broadcast_to(target >= 0, a.shape)
            ):
                raise ValueError("coverage")
        return final, future

    def evaluate(self):
        p = self.p
        v = self.voice
        runs = [self.cross(a, b) for a, b in splits(p)]
        h = self.train(usable(p), None if v else usable("weak"))
        direct = combine(self.raw(h)[:, : len(self.g)], v, self.g, self.st)
        np.testing.assert_allclose(
            direct, classify(p, "voice" if v else "home"), atol=1e-5
        )
        package = dict(
            scene=self.names[0],
            local=self.names[1],
            main=h,
            one=[u for _, f in runs for u in f[1]],
            two=[u for _, f in runs for u in f[2]],
        )
        save(package, MODELS / (p + "_calibration.json"))
        details = {}
        preds = {}
        for k in runs[0][0]:
            raw = np.mean([table[k] for table, _ in runs], axis=0)
            z = combine(raw[:, : len(self.g)], v, self.g, self.st)
            if k == "anchor":
                np.testing.assert_allclose(z, reference(p), atol=1.0e-5, equal_nan=True)
            valid = usable(p)[self.g]
            r = dict(total=report(self.labels[valid], z[valid] >= 0))
            preds[k] = {p: z}
            if not v:
                test = usable("weak")
                a = raw[0, len(self.g) :]
                peak = np.maximum.reduceat(a, self.ss)
                r["weak"] = report(self.wy[test], peak[test] >= 0)
                r["negative_windows"] = int(
                    ((a >= 0) & (test & ~self.wy)[self.h]).sum()
                )
                preds[k]["weak"] = peak
            print(
                p,
                k,
                *(r["total"][u] for u in ("tp", "fp", "fn")),
                r.get("negative_windows", ""),
                flush=True,
            )
            details[k] = r
        save(dict(results=details), RES / (p + "_bag67.json"))
        return preds


def record():
    r = Record(ROOT)
    pairs = []
    for p in ["valid", "cal"]:
        for k, parts in Training(p).evaluate().items():
            for q, z in parts.items():
                r.put(
                    q,
                    k,
                    z,
                    [p + "_bag67", "results", k, "weak" if q == "weak" else "total"],
                )
                if k != "anchor":
                    pairs.append((q, "anchor", k))
    r.finish()
    run(ROOT, pairs, "intervals67")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("valid", "cal", "record"))
    a = ap.parse_args()
    if a.step == "record":
        record()
    else:
        Training(a.step).evaluate()
