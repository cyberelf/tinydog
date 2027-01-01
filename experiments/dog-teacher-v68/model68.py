"""Fit portable final decision rules for two hypotheses from V51 and V52."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
if (ROOT.parent / "dog-teacher-v67").is_dir():
    sys.path[1:1] = [
        str(ROOT.parent / f"dog-teacher-v{i}") for i in (*range(67, 10, -1), 8, 6, 10)
    ]

import numpy as np
from aggregate14 import FILE, prior
from bias36 import design, targets
from damage34 import TIMING, VSCENE
from factor12 import fit, scores
from factor12 import threshold as household
from factor13 import collect
from fit12 import boundaries
from gated15 import REFERENCE
from learning import threshold
from rank28 import adjust
from residual41 import correction, panels
from switch18 import styles
from voicegate13 import matrix


def keys(branch):
    if branch == "voice":
        extra = [f"b29_lang{i}" for i in range(4)]
        return (
            VSCENE + [f"v29_lang{i}" for i in range(4)],
            [REFERENCE + extra, REFERENCE + extra + ["b18_chain"]],
            panels(True)["context"],
        )
    if branch == "home":
        return FILE, [TIMING + ["w39more_tracks"]], []
    raise ValueError(branch)


class Inputs:
    def __init__(self, p, branch):
        self.g, self.st = boundaries(p)
        self.voice = branch == "voice"
        scene, local, rest = keys(branch)
        read = matrix if self.voice else collect
        self.f = read(p, scene)
        self.z = [read(p, k) for k in local]
        if self.voice:
            self.extra = collect(p, rest)
        else:
            self.time = collect(p, TIMING)
        assert len(self.f) == len(self.st) and all(
            len(r) == len(self.g) for r in self.z
        )

    def contrast(self, raw):
        blank = np.empty((len(self.st), 0))
        d = SimpleNamespace(
            base=self.f, other=blank, st=self.st, g=self.g, time=self.time
        )
        return design(raw, d, blank)["contrast"]

    def evaluate(self, params):
        result = []
        scene = scores(self.f, params["file"])[self.g]
        for x, c in zip(self.z, params["heads"], strict=True):
            raw = scores(x, c["local"])
            m = self.extra if self.voice else self.contrast(raw)
            delta = ((m - c["mu"]) / c["sd"]).clip(-4.0, 4.0) @ np.asarray(c["update"])
            if self.voice:
                raw += delta.clip(-1.7, 1.7)
            else:
                raw += 0.65 * delta.clip(-2.5, 2.5)[self.g]
            result.append(adjust(raw, scene, self.voice) - c["cut"])
        z = np.stack(result)
        if z.shape != (len(self.z), len(self.g)) or not np.isfinite(z).all():
            raise ValueError("score")
        return z

    def combine(self, z):
        return styles(*z, self.g, self.st)["confirmed"] if self.voice else z[0]


def calibrate(d, cy, y, tr, weak=None, wy=None, w=None):
    def equal(x):
        return np.ones(x.shape[1]) / x.shape[1]

    if d.voice:
        file = fit(d.f[tr], cy[tr], np.ones(tr.sum()), equal(d.f), 0.012)
    else:
        file = fit(
            np.vstack([d.f[tr], weak.f[w]]),
            np.r_[cy[tr], wy[w]],
            np.r_[np.full(tr.sum(), 1.15), np.ones(w.sum())],
            prior(FILE, "clip"),
            0.005,
        )
    out = {"file": list(file), "heads": []}
    positive = tr & cy
    use = positive[d.g]
    for j, x in enumerate(d.z):
        init = equal(x) if d.voice else prior(keys("home")[1][j], "window")
        local = fit(
            x[use], y[use], np.ones(use.sum()), init, 0.006 if d.voice else 0.007
        )
        raw = scores(x, local)
        if d.voice:
            m = d.extra[use]
            mu = m.mean(0)
            sd = m.std(0).clip(0.35)
            update = correction(raw, x, d.extra, use, y, ("direct", 0.035, 1.0, True))[
                1
            ]
        else:
            m = d.contrast(raw)[positive]
            mu = m.mean(0)
            sd = m.std(0).clip(0.025)
            a = ((m - mu) / sd).clip(-4, 4)
            t = targets(raw, d, positive, y)["shift"]
            k = (a @ a.T) / a.shape[1]
            beta = np.linalg.solve(k + 3 * np.eye(len(k)), t - t.mean())
            # Fold the linear kernel into one vector. No training examples are stored.
            update = (a.T @ beta) / a.shape[1]
        out["heads"].append(
            dict(
                local=list(local),
                mu=mu.tolist(),
                sd=sd.tolist(),
                update=update.tolist(),
                cut=0.0,
            )
        )
    z = d.evaluate(out)
    if not d.voice:
        b = weak.evaluate(out)[0]
    for row, head in zip(z, out["heads"], strict=True):
        v = row[tr[d.g]]
        label = y[tr[d.g]]
        head["cut"] = float(
            threshold(v, label)[0]
            if d.voice
            else household(
                v,
                label,
                np.maximum.reduceat(b, weak.st)[w],
                wy[w],
                b[(w & ~wy)[weak.g]],
            )
        )
    return out


def parameters(branch):
    return json.loads((RES / (branch + "_rule68.json")).read_text())


def classify(p, branch):
    d = Inputs(p, branch)
    return d.combine(d.evaluate(parameters(branch)))
