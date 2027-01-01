"""Separate the home recording veto from the local timing decision."""

from pathlib import Path

import numpy as np
import run67
from factor12 import scores
from factor13 import collect
from fit12 import boundaries
from model68 import Inputs, parameters

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
PRIVATE = Path("local80")


def components(p):
    r = run67.rules("home")[0]
    g, st = boundaries(p)
    if r["style"] != "bounded":
        raise ValueError("V67")
    a = 1.5 * scores(collect(p, r["scene"]), r["file"])[g] + 0.55 - r["cut"]
    x = scores(collect(p, r["local"]), r["window"]) - r["cut"]
    d = Inputs(p, "home")
    q = parameters("home")
    (c,) = q["heads"]
    b = 1.5 * scores(d.f, q["file"])[g] + 0.55 - c["cut"]
    raw = scores(d.z[0], c["local"])
    m = d.contrast(raw)
    delta = ((m - c["mu"]) / c["sd"]).clip(-4.0, 4.0) @ np.asarray(c["update"])
    y = raw + 0.65 * delta.clip(-2.5, 2.5)[g] - c["cut"]
    np.testing.assert_allclose(
        np.minimum(x, a), run67.classify(p, "home"), atol=1.0e-10, rtol=0
    )
    np.testing.assert_allclose(
        np.minimum(y, b), d.combine(d.evaluate(q)), atol=1.0e-10, rtol=0
    )
    return a, x, b, y


def combinations(a, x, b, y):
    pairs = {
        "a": (a, x),
        "b": (b, y),
        "ab": (a, y),
        "ba": (b, x),
        "average": ((a + b) / 2, (x + y) / 2),
        "rescue": (np.maximum(a, b), x),
        "strict": (np.minimum(a, b), x),
        "gentle": (0.5 * a + 0.5 * b, 0.75 * x + 0.25 * y),
    }
    return pairs


def decision(pair, cut):
    a, x = pair
    return np.minimum(a - cut[0], x - cut[1])


def infer(p, key):
    import json

    params = json.loads((RES / "cuts80.json").read_text())[key]["final"]
    return decision(combinations(*components(p))[key.split("_")[0]], params)
