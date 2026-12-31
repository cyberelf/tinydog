"""Keep recording-level calibration folds together for matched waveform components."""

import json

from clean14 import clusters, reviewed, usable
from learning import save

from domain14 import RES

PATH = RES / "fold_groups14.json"


def build():
    parts = ("cal", "weak")
    left = {p: usable(p) for p in parts}
    out = []
    for group in clusters(reviewed("calibration_duplicates14")):
        remain = [[p, i] for p, i in group if p in parts and left[p][i]]
        if len(remain) >= 2:
            out.append(remain)
    print("retained calibration groups", len(out), [len(g) for g in out])
    save(dict(pairs=out), PATH)


def merge(cal, weak):
    rows = {"cal": cal.copy(), "weak": weak.copy()}
    groups = json.loads(PATH.read_text())["pairs"]
    for group in groups:
        p, i = group[0]
        target = rows[p][i]
        for q, j in group:
            assert rows[q][j] >= 0 and target >= 0
            rows[q][j] = target
    for group in groups:
        assert len({rows[p][i] for p, i in group}) == 1
    return rows["cal"], rows["weak"]


if __name__ == "__main__":
    build()
