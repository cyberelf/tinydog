"""Recompute all confusion tables without model weights or a numerical package."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TAGS = ("published", "development")
STAGES = ("overlap", "gate", "raw", "isolated")
CONFUSION = ("tp", "fp", "fn", "tn")


def read(name):
    return json.loads((RES / (name + ".json")).read_text())


def require(cond, what):
    if not cond:
        raise ValueError(what)


def verify(name, rows, r, ref):
    require(len(rows) == ref["groups"], name + " clusters")
    require(
        all(
            len(row) == 4 and all(type(x) is int and x >= 0 for x in row)
            for row in rows
        ),
        name + " row",
    )
    stats = list(map(sum, zip(*rows, strict=True)))
    require(stats == [r[k] for k in CONFUSION], name + " table")
    tp, fp, fn, _tn = stats
    require(
        sum(stats) == ref["units"] and tp + fn == ref["positives"],
        name + " denominator",
    )
    rates(name, r, tp, fp, fn)


def rates(name, r, tp, fp, fn):
    for key, num, den in (
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("f1", 2 * tp, 2 * tp + fp + fn),
    ):
        require(den and abs(r[key] - num / den) < 5.1e-9, name + " " + key)
        lo, hi = r[key + "_95"]
        require(0 <= lo <= hi <= 1, name + " interval")


def check_bouts(data):
    results = read("bouts")
    counts = read("bout_groups")
    schemes = set(TAGS + STAGES)
    labels = {
        "barkopedia_dev",
        "field_all",
        "play_broad",
        "play_without_pant",
        "play_bark",
    }
    require(
        results["gap"] == 1.5 and set(counts) == set(results["methods"]) == schemes,
        "bout inventory",
    )
    for m in schemes:
        values = results["methods"][m]
        require(set(values) == set(counts[m]) == labels, "bout labels")
        for key in labels:
            rows = counts[m][key]
            r = values[key]
            require(len(rows) == data["metrics"][key]["groups"], "bout groups")
            for row, base in zip(rows, counts["published"][key], strict=True):
                require(
                    len(row) == 4 and all(type(v) is int and v >= 0 for v in row),
                    "bout count",
                )
                tp, fp, fn, empty = row
                require(
                    tp + fn == base[0] + base[2] and empty <= fp, "bout denominator"
                )
                if key == "field_all":
                    require(
                        empty == (fp if tp + fn == 0 else 0), "background conditions"
                    )
            total = list(map(sum, zip(*rows, strict=True)))
            require(
                total == [r[j] for j in ("tp", "fp", "fn", "empty_fp")], "bout totals"
            )
            rates(m + "/" + key, r, *total[:3])
            if key == "field_all":
                overlap = results["background_cat"][m]
                require(
                    0
                    <= overlap["overlapping"]
                    <= overlap["on_cat_files"]
                    <= overlap["total"]
                    == total[-1]
                    and 0
                    <= overlap["cat_files_hit"]
                    <= overlap["cat_files"]
                    <= data["background"]["files"],
                    "cat overlap",
                )
                require(
                    abs(r["empty_per_hour"] - total[-1] / data["background"]["hours"])
                    < 0.000051,
                    "background rate",
                )
    return len(labels) * len(schemes)


def run():
    data, tables = read("report"), read("groups")
    prior = json.loads(
        (ROOT.parent / "dog-teacher-v12/results/quarantine.json").read_text()
    )
    require(
        data["cuts"]
        == {"published": prior["operating"], "development": prior["validation"]["cut"]},
        "cuts",
    )
    require(
        data["weight"]
        == "24c7e51d7f5628dbe59cac40f28975d824be9ec31c719684d0db5e164e331528",
        "weights",
    )
    totals = {"event": 51, "background": 608, "play": 30, "animals": 901}
    for p, n in totals.items():
        require(
            data["corpora"][p]["files"] + data["screening"]["removed"][p] == n,
            p + " population",
        )
    metrics = data["metrics"]
    expected = {
        "barkopedia_dev",
        "field_positive_files",
        "field_all",
        "field_mono",
        "field_recording",
        "play_broad",
        "play_without_pant",
        "play_bark",
        "animals_recording",
    }
    require(set(metrics) == set(tables) == expected, "metric inventory")
    for key, r in metrics.items():
        for tag in TAGS:
            verify(key, tables[key][tag], r[tag], r)
        for a, b in zip(
            tables[key]["published"], tables[key]["development"], strict=True
        ):
            require(
                a[0] + a[2] == b[0] + b[2]
                and a[1] + a[3] == b[1] + b[3]
                and a[0] <= b[0]
                and a[1] <= b[1],
                key + " nesting",
            )
        v = r["ranking"]
        n = r["positives"]
        fp = v["unavoidable_fp"]
        require(
            v["needed_tp"] == (95 * n + 99) // 100
            and v["max_fp_even_at_full_recall"] == n // 19,
            key + " 95% target",
        )
        require(
            v["impossible"] == (19 * fp > n)
            and math.isclose(v["precision_upper_bound"], n / (n + fp), abs_tol=5.1e-9),
            key + " bound",
        )
    for tag in TAGS:
        reference = prior["diagnostics"]["valid"][tag + "_cut"]
        require(
            all(
                metrics["barkopedia_dev"][tag][k] == reference[k] for k in CONFUSION[:3]
            ),
            "V12 parity",
        )
        a = metrics["field_positive_files"][tag]
        b = metrics["field_all"][tag]
        bg = data["background"][tag]
        require(
            a["tp"] == b["tp"]
            and a["fn"] == b["fn"]
            and a["fp"] + bg["windows"] == b["fp"],
            "background contribution",
        )
        require(
            sum(data["bark_false_positive_windows"][tag].values())
            == metrics["play_bark"][tag]["fp"],
            "bark errors",
        )
        require(
            data["play_coverage"]["Bark/yelp"][tag + "_windows"]
            == metrics["play_bark"][tag]["tp"],
            "bark coverage",
        )
    require(
        metrics["field_recording"]["units"]
        == data["corpora"]["event"]["files"] + data["corpora"]["background"]["files"],
        "recordings",
    )
    require(
        metrics["animals_recording"]["units"] == data["corpora"]["animals"]["files"],
        "clip units",
    )
    for stage in STAGES:
        result, runs = read(stage), read(stage + "_groups")
        require(
            set(result["metrics"]) == set(runs) == expected
            and result["stage"] == stage,
            "stage inventory",
        )
        require(
            result["threshold"] == (None if stage == "gate" else 0.671329140663147),
            "native cutoff",
        )
        if stage != "overlap":
            require(result["gate_threshold"] == 0.05, "candidate cutoff")
        for key, r in result["metrics"].items():
            verify(stage + "/" + key, runs[key], r, metrics[key])
            for x, y in zip(runs[key], tables[key]["published"], strict=True):
                require(
                    x[0] + x[2] == y[0] + y[2] and x[1] + x[3] == y[1] + y[3],
                    "cluster identity",
                )
    for stage in ("raw", "isolated"):
        gate = read("gate_groups")
        for key, rows in read(stage + "_groups").items():
            for (a, b, *_), (c, d, *_) in zip(rows, gate[key], strict=True):
                require(a <= c and b <= d, "prediction outside gate")
    votes = list(csv.DictReader((ROOT / "audit114.csv").read_text().splitlines()))
    require([int(row["sample"]) for row in votes] == list(range(16)), "audit")
    require(
        [row["included"] for row in votes]
        == ["no" if i in (1, 13) else "yes" for i in range(16)],
        "audit sampling frame",
    )
    require(
        Counter(row["case"] for row in votes)
        == dict.fromkeys(("hit", "long_miss", "short_miss", "extra"), 4),
        "audit strata",
    )
    require(
        Counter((row["case"], row["center_only"]) for row in votes)
        == {
            ("hit", "yes"): 3,
            ("hit", "uncertain"): 1,
            ("extra", "no"): 2,
            ("extra", "uncertain"): 2,
            ("short_miss", "yes"): 1,
            ("short_miss", "no"): 3,
            ("long_miss", "yes"): 1,
            ("long_miss", "no"): 3,
        },
        "field listening results",
    )
    animals = list(
        csv.DictReader((ROOT / "animal_audit114.csv").read_text().splitlines())
    )
    require([int(row["sample"]) for row in animals] == list(range(30)), "animal panel")
    require(
        Counter((row["case"], row["hearing"]) for row in animals)
        == {
            ("hit", "yes"): 12,
            ("hit", "no"): 2,
            ("hit", "uncertain"): 1,
            ("extra", "no"): 7,
            ("extra", "uncertain"): 8,
        },
        "animal listening results",
    )
    outdoor = list(
        csv.DictReader((ROOT / "outdoor_audit114.csv").read_text().splitlines())
    )
    require([int(row["sample"]) for row in outdoor] == list(range(22)), "outdoor panel")
    require(
        Counter((row["case"], row["hearing"]) for row in outdoor)
        == {
            ("hit", "yes"): 10,
            ("hit", "uncertain"): 1,
            ("extra", "yes"): 4,
            ("extra", "uncertain"): 3,
            ("extra", "no"): 4,
        },
        "outdoor listening results",
    )
    require(
        [row["frames"] for row in read("parity")] == [233, 8501, 1601],
        "PANNs samples",
    )
    require(
        all(
            row["differ"] == 0 and 0 <= row["max_error"] < 5e-4
            for row in read("parity")
        ),
        "PANNs check",
    )
    print(
        "V114 verified",
        len(expected) * (len(TAGS) + len(STAGES)),
        "confusion tables,",
        check_bouts(data),
        "bout results, fixed cuts and 68 listening records",
    )


if __name__ == "__main__":
    run()
