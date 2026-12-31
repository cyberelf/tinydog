"""Compute paired predictions on exactly the archived windows. No new operating point is fitted here."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sources import records, use_teacher

use_teacher()
from blind import windows
from data import R
from frontend import VARIANTS, process
from inference import Pipeline, combine, config
from stats import ranking, read_json, write_json
from v2_inference import config as v2config

MODES = ("context", "single", "wide")
TEACHERS = ("v2_context", "v3_context", "v2_single", "v3_single", "v3_wide")


def thresholds():
    cfg, prev = config(), v2config()
    out = {"v3_" + m: cfg[m]["threshold"] for m in MODES}
    out.update(
        {"v2_" + m: prev[m]["thresholds"]["recall90"] for m in ("context", "single")}
    )
    return out


class Teachers:
    def __init__(self):
        self.cfg = config()
        keys = {k for m in MODES for k in self.cfg[m]["weights"]}
        self.model = Pipeline(sorted(keys))

    def score(self, waveforms, variant, log=False):
        names = []
        starts = []
        arrays = []
        out = {k: [] for k in TEACHERS}

        def flush():
            n = len(arrays)
            if not n:
                return
            pred = self.model.scores(np.stack(arrays), np.array(names[-n:]))
            for key in ("v2_context", "v2_single"):
                out[key].append(pred[key])
            for m in MODES:
                out["v3_" + m].append(combine(self.cfg[m]["weights"], pred))
            arrays.clear()
            if log:
                print(variant, len(names), time.strftime("%T"), flush=True)

        for p, v in waveforms.items():
            for start, w in windows(process(v, variant)):
                arrays.append(w)
                names.append(p)
                starts.append(start)
            if len(arrays) >= 1280:
                flush()
        flush()
        values = {k: np.concatenate(v) for k, v in out.items()}
        assert all(
            len(x) == len(names) and np.isfinite(x).all() for x in values.values()
        )
        return np.array(names), np.array(starts), values


def main(args):
    dest = Path(args.dest)
    dest.mkdir(exist_ok=True, parents=True)
    net = Teachers()
    cuts = thresholds()
    for part in args.parts:
        raw = records(part)
        print(part, len(raw), "files verified", time.strftime("%T"), flush=True)
        reference = dict(np.load(R / (part + "_scores.npz")))
        levels = {
            n: float(10 * np.log10(max(1e-12, np.mean(v.astype("float64") ** 2))))
            for n, v in raw.items()
        }
        write_json(dest / (part + "_levels.json"), levels)
        variants = VARIANTS
        if part != "valid":
            locked = read_json(dest / "selection.json")
            for k, v in ranking(dest).items():
                assert locked[k] == v, k
            chosen = locked["selected"]
            variants = list(
                dict.fromkeys([chosen] + (["rms"] if part == "cal" else []))
            )
            # Check deterministic full recordings, including boundary windows, against archived raw predictions.
            interval = np.linspace(0, len(raw) - 1, 20, dtype=int)
            subset = {k: v for i, (k, v) in enumerate(raw.items()) if i in interval}
            ix = np.isin(reference["paths"], list(subset))
            names, starts, control = net.score(subset, "raw")
            np.testing.assert_array_equal(names, reference["paths"][ix])
            np.testing.assert_array_equal(starts, reference["offsets"][ix])
            flips = {
                k: int(
                    np.count_nonzero((reference[k][ix] >= cuts[k]) != (z >= cuts[k]))
                )
                for k, z in control.items()
            }
            err = {
                k: float(np.max(np.abs(reference[k][ix] - z)))
                for k, z in control.items()
            }
            print(part, "raw spot check", len(subset), len(names), flips, flush=True)
            assert sum(flips.values()) == 0
            write_json(
                dest / (part + "_control.json"),
                {
                    "files": list(subset),
                    "windows": len(names),
                    "flips": flips,
                    "max_error": err,
                },
            )
        for name in variants:
            begin = time.monotonic()
            names, starts, scores = net.score(raw, name, log=True)
            assert np.array_equal(names, reference["paths"]) and np.array_equal(
                starts, reference["offsets"]
            )
            if name == "raw":
                flips = {
                    k: int(
                        np.count_nonzero((reference[k] >= cuts[k]) != (z >= cuts[k]))
                    )
                    for k, z in scores.items()
                }
                err = {
                    k: float(np.max(np.abs(reference[k] - z)))
                    for k, z in scores.items()
                }
                print(part, "raw control:", flips, err, flush=True)
                (dest / (part + "_control.json")).write_text(
                    json.dumps({"flips": flips, "max_error": err}, indent=2)
                )
                assert sum(flips.values()) == 0
            np.savez_compressed(
                dest / (part + "_" + name + ".npz"),
                paths=names,
                offsets=starts,
                **scores,
            )
            print(
                "saved",
                part,
                name,
                len(starts),
                round(time.monotonic() - begin, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+", choices=("valid", "cal", "test"))
    p.add_argument("--dest", default="scores")
    main(p.parse_args())
