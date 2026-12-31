"""Test output availability on uncut recordings. Treat breed suffixes only as weak proxies."""

import csv
import json
from collections import defaultdict

import numpy as np
from audio_data import ROOT, R, feat, read, wave
from predict import combine, predict, trios, windows
from temporal import PROFILES


def run():
    truth = defaultdict(list)
    for r in read("windows.csv"):
        if r["split"] == "-1" and r["breed"] == "-1":
            truth[r["path"]].append(int(r["dog"]))
    samples = []
    starts = []
    files = []
    for name in truth:
        t, w = windows(wave(name))
        starts.extend(t)
        samples.extend(w)
        files.extend([name] * len(t))
    starts = np.asarray(starts)
    files = np.asarray(files)
    x = np.concatenate(
        [feat(np.stack(samples[i : i + 64])) for i in range(0, len(samples), 64)]
    )
    labels = [
        "chihuahua",
        "german_shepherd",
        "husky",
        "pitbull",
        "shiba_inu",
        "labrador",
    ]
    output = {}
    results = []
    for key, file in PROFILES.items():
        spec = json.loads((ROOT / file).read_text())
        s, z = combine(spec, predict(spec, x))
        hit = hit2 = any_hit = any_hit2 = actual = emitted = bg = bg_out = bg_any = 0
        for path, events in truth.items():
            j = files == path
            t = starts[j]
            v = z[j]
            q = s[j]
            b = next(i for i, k in enumerate(labels) if path.endswith("_" + k + ".wav"))
            first = np.flatnonzero(q >= spec["threshold"])
            group = next(trios(t, q, spec["threshold"]), None)
            p = (
                np.argsort(-v[group].sum(0), kind="stable")[:2].tolist()
                if group
                else []
            )
            single = (
                np.argsort(-v[first[0]], kind="stable")[:2].tolist()
                if len(first)
                else []
            )
            results.append(
                [
                    key,
                    path,
                    int(any(events)),
                    b,
                    *([*single] if single else [-1, -1]),
                    *([*p] if p else [-1, -1]),
                ]
            )
            if not any(events):
                bg += 1
                bg_out += int(bool(p))
                bg_any += int(bool(single))
            elif b != 5:
                actual += 1
                emitted += int(bool(p))
                hit += int(b in p[:1])
                hit2 += int(b in p)
                any_hit += int(b in single[:1])
                any_hit2 += int(b in single)
        output[key] = dict(
            positive_five_breed_files=actual,
            first_detection_hits=any_hit,
            first_detection_hits2=any_hit2,
            files_with_trio=emitted,
            trio_hits=hit,
            trio_hits2=hit2,
            background_files=bg,
            background_any=bg_any,
            background_trio=bg_out,
        )
    print(output)
    (R / "continuous.json").write_text(json.dumps(output, indent=2) + "\n")
    with (R / "continuous.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "profile",
                "path",
                "dog",
                "weak_breed",
                "first1",
                "first2",
                "trio1",
                "trio2",
            ]
        )
        w.writerows(results)


if __name__ == "__main__":
    run()
