"""Re-evaluate single models and ensembles with common folds and timing diagnostics."""

import argparse
import aggregate14
import bytype14
from strata17 import RES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    a = ap.parse_args()
    aggregate14.RES = RES
    bytype14.RES = RES
    bytype14.compare(a.name + "_types", ["w14_all", "w14_near"] + a.keys)
    aggregate14.compare(a.name, [], ["full"], [], a.keys)
