"""Check the BA selections, matched baselines, deployment and arithmetic offline."""

import csv
import hashlib
import math
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D.parent / "dog-esp32-v1"), str(D / "tools")]
import check as v1
from summary5 import FIELDS, PAIRS, SOURCES, baseline, choices, stats, summarize


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    folder = D / "results"

    def read(k):
        return v1.read(k, D)

    lock = read("frozen")
    assert lock["metric"] == "balanced_accuracy"
    assert (
        lock["development_sha256"]
        == hashlib.sha256((folder / "development.json").read_bytes()).hexdigest()
    )
    dev, report, paired = read("development"), read("report"), read("paired")
    assert paired["baseline"] == PAIRS and paired["replicates"] == 10000
    assert set(dev["runs"]) == {
        "ba_" + src + "_" + cfg
        for src, configs in SOURCES.items()
        for cfg in configs.split()
    }
    expected = {**v1.EXPECTED, "tiny": set(v1.COVERAGE)}
    for row in dev["runs"].values():
        c = row["config"]
        assert c["future"] == 0 and 0 < c["best"]["epoch"] <= c["epochs"]
        rec = row["screen"]
        assert (
            set(rec["metrics"])
            == {"voice": {"valid"}, "home": {"cal"}, "joint": {"valid", "cal"}}[
                row["task"]
            ]
        )
        scores = []
        for s, x in rec["metrics"].items():
            v1.check_counts(x, v1.COVERAGE[s][1])
            scores.append(stats(x)["ba"])
        assert math.isclose(sum(scores) / len(scores), 100 * rec["mean_ba"])
    selected = choices(dev["runs"])
    assert (
        selected == dev["selected"] == {k: v["name"] for k, v in lock["models"].items()}
    )
    sizes, pcm = read("resources"), read("pcm")
    ref = baseline()
    totals = {}
    with (folder / "baseline.csv").open() as f:
        for row in csv.DictReader(f):
            rows = totals.setdefault((row["model"], row["split"]), [])
            assert int(row["group"]) == len(rows)
            rows.append(tuple(int(row[k]) for k in FIELDS))
    with (folder / "groups.csv").open() as f:
        for row in csv.DictReader(f):
            if row["mode"] == "common" and row["split"] not in ("valid", "cal"):
                a = totals[row["model"], row["split"]][int(row["group"])]
                for i in (0, 1):
                    assert a[i] + a[i + 2] == int(row[FIELDS[i]]) + int(
                        row[FIELDS[i + 2]]
                    )
    for k, parts in expected.items():
        item = lock["models"][k]
        assert sizes[k]["model"] == dev["runs"][selected[k]]["model_bytes"]
        assert item["common"] == item["cuts"]["cal"] == item["cuts"]["valid"]
        for r in pcm[k].values():
            assert (
                r["files"] == 10
                and r["decision_errors"] == 0
                and r["max_difference"] < 5e-5
            )
        assert set(pcm[k]) == set(item["metrics"]) == parts & {"valid", "cal"}
        est, delta = {}, {}
        for part in parts:
            r = report[k][part]
            assert r["common"] == r["preset"]
            est[part] = stats(r["common"]["windows"])["ba"]
            if part in item["metrics"]:
                continue
            prev = ref[PAIRS[k], part]
            groups = totals.pop((k, part))
            assert len(groups) == r["groups"]
            assert tuple(map(sum, zip(*groups))) == tuple(int(prev[x]) for x in FIELDS)
            delta[part] = est[part] - stats(prev)["ba"]
        actual = sum(est[p] for p in item["metrics"]) / len(item["metrics"])
        assert math.isclose(actual, item["mean_ba"] * 100)
        if len(delta) == 3:
            for a in (est, delta):
                a["two"] = (a["test"] + a["fresh"]) / 2
        for name, v in (("ba_pct", est), ("delta_ba_pp", delta)):
            saved = paired[name][k]
            assert set(saved) == set(delta)
            for part, ci in saved.items():
                assert ci["lo"] <= ci["hi"] and math.isclose(
                    v[part], ci["estimate"], abs_tol=1e-10
                )
    assert not totals
    assert (folder / "summary.csv").read_text() == summarize(folder)
    v1.main(
        D,
        expected=expected,
        reserved_kib={
            "accuracy": 164,
            "compact": 108,
            "tiny": 72,
            "voice": 164,
            "home": 164,
        },
        channels={k: (32 if k == "tiny" else 64) for k in PAIRS},
    )
    print(
        f"V5 BA verified across {len(dev['runs'])} training runs and five deployed profiles"
    )


if __name__ == "__main__":
    main()
