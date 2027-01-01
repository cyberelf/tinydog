"""Reconstruct aggregate metrics with Python's standard library, without source keys."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
NAMES = ["v2", "home67", "home68"]


def numbers(tp, fp, fn, tn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        passed=bool(
            tp + fn and 20 * tp >= 19 * (tp + fp) and 20 * tp >= 19 * (tp + fn)
        ),
    )


def confusion(hit, ref):
    if len(hit) != len(ref) or not set(hit + ref) <= {"0", "1"}:
        raise ValueError("binary")
    counter = Counter(zip(hit, ref, strict=True))
    return [counter[a, b] for a, b in ("11", "10", "01", "00")]


def summarize(rows):
    out = {}
    for title, data in [("all", rows), ("strict", [r for r in rows if r["keep"]])]:
        ref = "".join(r["truth"] for r in data)
        table = {}
        for name in NAMES:
            pred = "".join(r[name] for r in data)
            if any(len(r[name]) != len(r["truth"]) for r in data):
                raise ValueError("shape")
            metrics = numbers(*confusion(pred, ref))
            empty = [r for r in data if "1" not in r["truth"]]
            total = [r for r in data if "1" in r["truth"]]
            fp = sum(r[name].count("1") for r in empty)
            miss = sum(r["truth"].count("1") for r in total if "1" not in r[name])
            metrics.update(
                positive_recordings=len(total),
                missed_recordings=sum("1" not in r[name] for r in total),
                negative_recordings=len(empty),
                spurious_recordings=sum("1" in r[name] for r in empty),
                fp_in_empty=fp,
                fp_in_positive=metrics["fp"] - fp,
                fn_in_silent_predictions=miss,
                fn_in_partial=metrics["fn"] - miss,
            )
            table[name] = metrics
        out[title] = dict(
            files=len(data),
            groups=len({r["group"] for r in data}),
            windows=len(ref),
            positive=ref.count("1"),
            models=table,
        )
    return out


def check():
    rows = json.loads((RES / "anonymous72.json").read_text())
    result = summarize(rows)
    if result != json.loads((RES / "metrics72.json").read_text()):
        raise ValueError("aggregate")
    audit = json.loads((RES / "groups72.json").read_text())
    if [result["all"][k] for k in ("files", "groups", "windows", "positive")] != [
        692,
        668,
        13022,
        1097,
    ]:
        raise ValueError("unexpected count")
    if (
        result["strict"]["files"] != audit["strict_files"]
        or result["strict"]["groups"] != audit["strict_groups"]
    ):
        raise ValueError("subset")
    if any(
        len({x["keep"] for x in rows if x["group"] == g}) != 1
        for g in {x["group"] for x in rows}
    ):
        raise ValueError("group split")
    if [result["all"]["models"]["v2"][k] for k in ("tp", "fp", "fn", "tn")] != [
        684,
        76,
        413,
        11849,
    ]:
        raise ValueError("V2")
    sealed = json.loads((RES / "predictions72.json").read_text())
    if (
        sealed["lock"]
        != hashlib.sha256((RES / "protocol72.json").read_bytes()).hexdigest()
    ):
        raise ValueError("lock")
    for name, h in sealed["decisions"].items():
        if (
            hashlib.sha256(bytes(int(v) for r in rows for v in r[name])).hexdigest()
            != h
        ):
            raise ValueError("decision hash")
    for k, key in [("group", "groups_digest"), ("keep", "strict_digest")]:
        v = json.dumps([r[k] for r in rows], separators=(",", ":"))
        if hashlib.sha256(v.encode()).hexdigest() != audit[key]:
            raise ValueError("group assignments")
    stats = json.loads((RES / "paired72.json").read_text())
    for part in result:
        for name, r in result[part]["models"].items():
            p, q = r["precision"], r["recall"]
            harmonic = 2.0 * p * q / (p + q) if p + q else 0.0
            if not math.isclose(harmonic, r["f1"], abs_tol=1.0e-14):
                raise ValueError("F1")
            if r["passed"] != (p >= 0.95 and q >= 0.95):
                raise ValueError("targets")
            print(
                part,
                name,
                r["tp"],
                r["fp"],
                r["fn"],
                "P %.2f R %.2f F %.2f"
                % (100 * r["precision"], 100 * r["recall"], 100 * r["f1"]),
                flush=True,
            )
        for a, b in [(NAMES[0], NAMES[2]), (NAMES[1], NAMES[2])]:
            for m in ("precision", "recall", "f1"):
                d = result[part]["models"][b][m] - result[part]["models"][a][m]
                val = stats[part][a + "_to_" + b][m]
                if (
                    not math.isclose(d, val["difference"], abs_tol=1.0e-13)
                    or not -1 <= val["low"] <= val["high"] <= 1
                ):
                    raise ValueError("paired")


if __name__ == "__main__":
    check()
