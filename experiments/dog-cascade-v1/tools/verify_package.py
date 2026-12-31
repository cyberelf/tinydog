"""Audit the package with only the Python standard library, independent of the metrics implementation."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads((ROOT / p).read_text())


def sha(file):
    return hashlib.sha256((ROOT / file).read_bytes()).hexdigest()


def match(actual, expected):
    assert abs(actual - expected) < 1e-12, (actual, expected)


def check_image(folder):
    model, front, level = folder.name.split("_")
    weights = (ROOT / "esp32/profiles" / model / "slot0.tflite").read_bytes()
    cfg = load("selection.json")
    assert hashlib.sha256(weights).hexdigest() == cfg["networks"][model]["sha256"]
    assert weights[4:8] == b"TFL3"
    app = (folder / "tiny_dog.bin").read_bytes()
    assert app.count(weights) == 1 and len(app) <= 2**20
    lines = (folder / "flash_args").read_text().splitlines()
    slots = {
        int(a, 0): folder / f
        for a, f in [line.split() for line in lines[1:] if line.strip()]
    }
    assert set(slots) == {0x1000, 0x8000, 0x10000}
    end = 0
    for a, p in sorted(slots.items()):
        assert p.resolve().is_relative_to(folder.resolve()) and a >= end
        end = a + p.stat().st_size
        assert end <= 2**21
    s = (folder / "boot.txt").read_text()
    tag = (
        f"SELFTEST OK model={model} raw={int(front == 'raw')} target={level} windows=12"
    )
    assert tag in s
    calls = int(re.search(r"calls=(\d+)", s)[1])
    cut = cfg["gates"][front][level]["cut"]
    assert f"ready gate_cut={cut} " in s
    symbols = (ROOT / "esp32/main/golden.hpp").read_text()
    symbol = "pcm" if front == "raw" else "mel"
    line = re.search("reference_" + symbol + r"\[\] = \{(.*?)\}", symbols, re.DOTALL)[1]
    assert sum(int(v) >= cut for v in line.split(",") if v.strip()) == calls
    print(folder.name, len(app), "bytes, network and startup verified")


def check_csv(k, m):
    columns = ["base", "mel_990", "raw_990", "mel_fused", "mel_fused_all", "raw_fused"]
    keys = [(tag, a) for tag in ("accuracy", "compact", "adapted") for a in columns]
    truth = 0
    seen = set()
    counter = {key: [0, 0, 0, 0, 0] for key in keys}
    missed = {}
    passed = {}
    with (ROOT / "results" / (k + "_windows.csv")).open() as f:
        for row in csv.DictReader(f):
            key = (row["path"], row["start_s"])
            assert key not in seen
            seen.add(key)
            y = int(row["dog"])
            truth += y
            for gate in m["gates"]:
                z = int(row[gate + "_score"])
                flag = int(z >= m["gates"][gate]["990"]["cut"])
                assert flag == int(row[gate + "_pass"])
                for r, v in m["gates"][gate].items():
                    idx = (gate, r)
                    passed[idx] = passed.get(idx, 0) + (z >= v["cut"])
                    missed[idx] = missed.get(idx, 0) + (z < v["cut"] and y == 1)
            for name, policy in keys:
                b = int(row[name + "_" + policy])
                assert b in (0, 1)
                call = (
                    1
                    if policy in ["base", "mel_fused_all"]
                    else int(row[policy.split("_")[0] + "_pass"])
                )
                assert not b or call
                if policy.endswith("_990"):
                    assert b == call * int(row[name + "_base"])
                u = counter[name, policy]
                u[0 if b and y else 1 if b else 2 if y else 3] += 1
                u[4] += call
    assert len(seen) == m["windows"] and truth == m["positive"]
    for (gate, r), v in passed.items():
        a = m["gates"][gate][r]
        assert len(seen) - v == a["skipped"] and missed[gate, r] == a["fn"]
        match(1 - missed[gate, r] / truth, a["recall"])
    for (name, policy), counts in counter.items():
        a = m["networks"][name][policy]
        assert [a[t] for t in ("tp", "fp", "fn", "tn", "calls")] == counts
        tp, fp, fn, _tn, _ = counts
        match(tp / (tp + fp), a["precision"])
        match(tp / (tp + fn), a["recall"])
        match(2 * tp / (2 * tp + fp + fn), a["f1"])
    print(
        k,
        len(seen),
        "unique windows checked, every gate and",
        len(keys),
        "network policies",
    )


def main():
    sel = load("selection.json")
    seal = load("results/predictions.json")
    grade = load("results/graded.json")
    assert sel["frozen_utc"] <= seal["sealed_utc"] <= grade["graded_utc"]
    assert sha("selection.json") == seal["selection"]
    for name, h in sel["hashes"].items():
        assert sha(name) == h, name
    for name, h in grade["hashes"].items():
        assert sha("results/" + name) == h, name
    for p in sorted((ROOT / "firmware").glob("*")):
        if p.is_dir():
            check_image(p)
    for k, m in load("results/metrics.json").items():
        assert sha("results/" + k + "_scores.npz") == seal["entries"][k]["sha256"]
        check_csv(k, m)


if __name__ == "__main__":
    main()
