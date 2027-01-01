"""Recount every V86 decision from aggregated, anonymous file counts."""

import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "results" / (name + "86.json")).read_text())


def verify():
    schemes = read("files")
    ref = read("changes")
    counts = read("counts")
    n = 0
    for p, size, num, frames in [
        ("cal", 587, 77, 851),
        ("weak", 1201, 191, None),
        ("history", 666, 80, 1069),
    ]:
        r = counts[p]
        assert sum(i[0] for i in r["rows"]) == size
        assert sum(i[0] * i[1] for i in r["rows"]) == num
        if frames is not None:
            assert sum(i[0] * i[2] for i in r["rows"]) == frames
        ix = {k: j for j, row in enumerate(r["rules"]) for k in row}
        assert len(ix) == sum(map(len, r["rules"]))
        assert sorted(ix) == sorted(
            f"{k}_{t}_{a}"
            for k, t, a in product(schemes, ["confident", "likely", "all"], [1, 4, 6])
        )
        ix["base"] = -1
        assert sorted(ix) == sorted(ref[p])
        for k, j in ix.items():
            out = dict(miss=0, false_files=0, false_windows=0, removed=0)
            if frames is not None:
                out.update(tp=0, fp=0, fn=0)
            for m, lab, gt, hits, alerts, flags in r["rows"]:
                assert m > 0 and lab in (0, 1) and alerts >= 0
                assert len(flags) == len(set(flags)) and all(
                    0 <= x < len(r["rules"]) for x in flags
                )
                off = j in flags
                a = 0 if off else alerts
                out["miss"] += m * int(lab and not a)
                out["false_files"] += m * int(not lab and a > 0)
                out["false_windows"] += m * (not lab) * a
                out["removed"] += m * (alerts - a)
                if frames is not None:
                    assert lab == int(gt > 0) and 0 <= hits <= min(gt, alerts)
                    h = 0 if off else hits
                    out["tp"] += m * h
                    out["fp"] += m * (a - h)
                    out["fn"] += m * (gt - h)
                else:
                    assert hits == gt == -1
            if out != ref[p][k]:
                raise ValueError((p, k))
            n += 1
    print("V86 verified", n, "file veto summaries")


if __name__ == "__main__":
    verify()
