"""Validate the completed portions of the offline and live experiments."""

from pathlib import Path
from math import isfinite
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def version(n):
    return ROOT / "experiments" / f"dog-teacher-v{n}"


sys.path[:0] = [str(version(n)) for n in (91, 103, 104)]
from verify91 import load, rows, check, SIZES
from check103 import verify_bank, POSITIVES
from check104 import verify_train


def read(n, f):
    return load(version(n) / "results" / (f + ".json"))


def prior():
    total = 0
    for n, key, p, count in [
        (38, "voice38", "valid", 6),
        (38, "home38", "cal", 6),
        (69, "b69", "valid", 10),
    ]:
        r = read(n, key)
        if r["part"] != p or len(r["results"]) != count:
            raise ValueError("branch")
        for entry in r["results"].values():
            check(entry["oof"], *SIZES[p][2:])
            total += 1
    x = read(95, "valid_metrics95")
    if rows("valid", x) != 201:
        raise ValueError("prompt coverage")
    total += len(x)
    a = read(97, "grid97")
    if sum(d["windows"] for d in a.values()) != 94896 or any(
        d["errors"] for d in a.values()
    ):
        raise ValueError("training grid")
    r = read(97, "b_all_9703")
    if len(r["loss"]) != 16 or not all(isfinite(z) for z in r["loss"]):
        raise ValueError("completed seed")
    for tag, p in [
        ("first98", "cal"),
        ("first98", "weak"),
        ("home98", "cal"),
        ("home98", "weak"),
        ("pilot98", "valid"),
        ("voice98", "valid"),
    ]:
        bank = read(98, f"{tag}_{p}_metrics")
        if "anchor" not in bank or not bank:
            raise ValueError("controls")
        total += rows(p, bank)
    for tag in ["initial", "temporal"]:
        bank = read(100, tag + "_metrics100")
        dif = read(100, tag + "_changes100")
        if set(bank) != set(dif) or rows("valid", bank) != 112:
            raise ValueError("combinations")
        base = bank["v85"]["windows"]
        for name, v in dif.items():
            z = bank[name]["windows"]
            if (
                v["changes"] != v["fixed"] + v["new"]
                or z["fp"] + z["fn"] != base["fp"] + base["fn"] + v["new"] - v["fixed"]
            ):
                raise ValueError("paired differences")
        total += len(bank)
    s = read(101, "standard101")
    if set(s) != set(POSITIVES):
        raise ValueError("views")
    for h in s.values():
        values = [u for b in h.values() for u in b.values()]
        if len(h) != 8 or len(values) != 78 or not all(0 <= y <= 1 for y in values):
            raise ValueError("ranking")
    return total


def live():
    total = 0
    for n, tag in [(105, "basic105"), (111, "yam/mix111"), (112, "norm112")]:
        for p in POSITIVES:
            b = read(n, tag + "_" + p)
            if len(b) != 6:
                raise ValueError("streaming coverage")
            total += verify_bank(b, p)
    for name in ["ced", "tags", "joint"]:
        for seed in (10403, 10427):
            verify_train(read(105, f"{name}/voice_early_{seed}"), dict(strong=1268))
        bank = read(105, f"{name}/{name}105_valid")
        if len(bank) != 8:
            raise ValueError("score count")
        total += verify_bank(bank, "valid")
    for style in ["onset", "event", "active", "pulse"]:
        for seed in [11101, 11111]:
            a = read(111, f"yam/mix_{style}_{seed}")
            if (
                a["ticks"] != 161129
                or a["trees"] != 275
                or a["prefixes"] != 47
                or a["features"] != 180
            ):
                raise ValueError("tree")
    v = read(108, "direct108t5_valid")
    if len(v) != 8 or v["near"]["matched"] != 91:
        raise ValueError("class map")
    total += verify_bank(v, "valid")
    a = read(108, "proof108_mps_5")
    if (
        a["standard_max"] > 1e-5
        or a["earlier_max"] > 1e-5
        or read(105, "prefix105_mps")["earlier_max"] > 1e-5
        or read(112, "prefix112_norm_mps")["worst"] > 1e-5
    ):
        raise ValueError("prefix")
    for n, name, p, key, expected in [
        (105, "ced/ced105", "valid", "voice_early_active", (107, 41, 42, 102)),
        (111, "yam/mix111", "cal", "event", (53, 67, 59, 48)),
        (111, "yam/mix111", "anonymous72", "event", (87, 46, 40, 77)),
        (112, "norm112", "anonymous72", "local", (89, 53, 38, 74)),
    ]:
        row = read(n, name + "_" + p)[key]
        if (
            tuple(row["metrics"][k] for k in ("tp", "fp", "fn")) + (row["fast"],)
            != expected
        ):
            raise ValueError("reported examples")
    return total


def main():
    print("Verified", prior(), "offline comparisons and", live(), "streaming scores")
    for n in (96, 99, 104, 106, 107, 109, 110, 113, 114):
        filename = "review113.py" if n == 113 else f"check{n}.py"
        subprocess.run([sys.executable, version(n) / filename], check=True)


if __name__ == "__main__":
    main()
