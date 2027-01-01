"""Verify grouped results and optionally the complete private deployment directory."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
COUNTS = ("tp", "fp", "fn", "tn")
COVERAGE = {
    "valid": (200, 1903, 908, 41),
    "cal": (587, 11093, 851, 585),
    "fresh": (997, 18724, 1851, 997),
    "test": (345, 3494, 1805, 84),
    "anonymous72": (666, 12556, 1069, 642),
}
EXPECTED = {
    "accuracy": set(COVERAGE),
    "compact": set(COVERAGE),
    "voice": {"valid", "test"},
    "home": {"cal", "fresh", "anonymous72"},
}


def read(stem, root=D):
    return json.loads((root / "results" / (stem + ".json")).read_bytes())


def check_counts(row, n):
    tp, fp, fn, _tn = values = tuple(row[k] for k in COUNTS)
    assert min(values) >= 0 and sum(values) == n
    for metric, num, den in [
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("f1", 2 * tp, 2 * tp + fp + fn),
    ]:
        assert math.isclose(row[metric], num / max(1, den), abs_tol=1e-12)
    return values


def check_private(folder, lock, resources):
    from tools.resources import measure

    native = json.loads((folder / "native.json").read_bytes())
    for key, r in lock["models"].items():
        p = folder / "profiles" / key
        assert measure(p, r) == resources[key]
        for fn, digest in native[key].items():
            assert hashlib.sha256((p / fn).read_bytes()).hexdigest() == digest
        for fn, digest in r["sha256"].items():
            path = Path(fn)
            if len(path.parts) > 1:
                src = p / path.name
            elif path.suffix == ".tflite":
                src = p / "dog.tflite"
            else:
                src = folder / "models" / path
            assert hashlib.sha256(src.read_bytes()).hexdigest() == digest, src


def main(
    root=D, *, reserved_kib=None, expected=EXPECTED, primary="accuracy", channels=None
):
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks")
    lock, report = read("frozen", root), read("report", root)
    resources, parity, errors = (
        read(k, root) for k in ("resources", "parity", "errors")
    )
    assert (
        set(lock["models"])
        == set(report)
        == set(expected)
        == set(resources)
        == set(parity)
        == set(errors)
    )
    assert (lock["primary"], lock["threshold"], lock["goal"]) == (
        primary,
        "common",
        0.90,
    )
    totals = defaultdict(list)
    with (root / "results" / "groups.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["model"], r["split"], r["mode"])
            assert int(r["group"]) == len(totals[key])
            row = tuple(int(r[k]) for k in COUNTS)
            assert min(row) >= 0 and sum(row) > 0
            totals[key].append(row)
    for model, parts in report.items():
        assert set(parts) == expected[model]
        width = channels[model] if channels is not None else 64
        resource = resources[model]
        assert resource["app"] <= 0x1F0000
        assert (
            resource["head"] + resource["tflite"] == resource["model"] < resource["app"]
        )
        sim = resource["qemu"]
        kib = 164 if reserved_kib is None else reserved_kib[model]
        assert sim["arena"] <= sim["reserved"] == kib * 1024
        assert len(sim["checks"]) == 3 and sim["i2s_ready"]
        assert set(parity[model]) == {"valid", "cal"}
        for d in parity[model].values():
            assert (
                d["mismatches"] == d["max_lsb"] == 0
                and d["vcodes"] == d["windows"] * 6 * width
            )
            assert 0 < d["positives"] < d["windows"]
        for p, d in parts.items():
            assert (
                tuple(d[k] for k in ("samples", "windows", "positive", "groups"))
                == COVERAGE[p]
            )
            assert d["error"] < 5e-5
            c = d["ceiling"]
            assert c["needed_tp"] == (9 * d["positive"] + 9) // 10
            assert c["unavoidable_fp"] > c["max_fp_all_tp"] == d["positive"] // 9
            for mode in ("common", "preset"):
                rows = totals.pop((model, p, mode))
                m = d[mode]
                assert len(rows) == d["groups"]
                counts = check_counts(m["windows"], d["windows"])
                assert tuple(map(sum, zip(*rows))) == counts
                assert counts[0] + counts[2] == d["positive"]
                check_counts(m["files"], d["samples"])
                a = m["alarm"]
                assert (
                    0
                    <= a["fast"]
                    <= a["matched"]
                    <= min(a["episodes"], a["alarms"] - a["empty_alarms"])
                )
                if p in ("valid", "cal"):
                    assert m["windows"] == lock["models"][model]["metrics"][p][mode]
            if p in ("test", "fresh"):
                err = errors[model][p]
                for group in ("deployed", "diagnostic_at_90_recall"):
                    detail = err[group]
                    assert (
                        sum(detail["fp_" + k] for k in ("empty", "near", "elsewhere"))
                        == detail["fp"]
                    )
                    assert detail["fn_le350ms"] + detail["fn_gt350ms"] == detail["fn"]
                    assert detail["tp"] + detail["fn"] == d["positive"]
                    if group == "deployed":
                        assert all(
                            detail[k] == d[err["mode"]]["windows"][k]
                            for k in COUNTS[:3]
                        )
                    else:
                        assert (
                            detail["fp"] == c["unavoidable_fp"]
                            and detail["tp"] >= c["needed_tp"]
                        )
    assert not totals
    if len(sys.argv) > 1:
        check_private(Path(sys.argv[1]), lock, resources)
    print(f"{root.name} grouped counts, scores, error breakdown and boot records OK")


if __name__ == "__main__":
    main()
