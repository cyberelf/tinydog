"""File-level audio questions and time-localized calibration, by channel."""

from pathlib import Path
import argparse
import gated15
from voicegate13 import matrix
from learning import stats, display
from learn13 import truth

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("questions", nargs="+")
    a = ap.parse_args()
    gated15.RES = RES
    cases = []
    for q in a.questions:
        t = "tag16_" + q
        scores = matrix("valid", [t])[:, 0]
        y = truth("valid", "dog")
        display(t, stats(scores, y))
        print(
            "median, positive and negative",
            *[round(float(__import__("numpy").median(scores[u])), 2) for u in (y, ~y)],
        )
        gated15.SETS[t] = ([t], [])
        cases.append(t)
    gated15.compare(a.name, cases + ["speech"])
