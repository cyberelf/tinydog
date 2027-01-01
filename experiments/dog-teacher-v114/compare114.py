"""Recompute the same evaluation units for upstream-style block merging."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from cache11 import CACHE
from canine import DOG_HASH
from targets import wins

from gate114 import GATE, SHA
from infer114 import digest
from measures114 import counts, report
from overlap114 import CUT
from score114 import animal_errors, join, load_raw


def stage(p, mode, frozen):
    base = CACHE / p
    path = base / "gate114.json"
    info = json.loads(path.read_text())
    if info["inputs"] != frozen["inputs"] or info["cut"] != GATE:
        raise ValueError("gate mismatch")
    if mode == "gate":
        return [
            [(a / 16000, b / 16000) for a, b in row] for row in info["candidates"]
        ], digest(path)
    second = base / "cascade114.json"
    data = json.loads(second.read_text())
    if data["gate"] != digest(path) or data["cut"] != CUT or data["weight"] != DOG_HASH:
        raise ValueError("cascade mismatch")
    return data["segments"][mode], digest(second)


def read_part(p, skip, mode, loaded=None):
    data, frozen = load_raw(p) if loaded is None else loaded
    if mode == "overlap":
        path = CACHE / p / "overlap114.json"
        rows = json.loads(path.read_text())
        if (
            rows["inputs"] != frozen["inputs"]
            or rows["weight"] != DOG_HASH
            or rows["threshold"] != CUT
        ):
            raise ValueError("native track mismatch")
        spans, checksum = rows["segments"], digest(path)
    else:
        spans, checksum = stage(p, mode, frozen)
    if len(spans) != len(data):
        raise ValueError("length")
    clip = join(p, data, skip)
    predicted = [ev for i, ev in enumerate(spans) if i not in skip]
    pairs = list(zip(clip, predicted, strict=True))
    for c, events in pairs:
        if any(not (0 <= a < b <= c.samples / 16000) for a, b in events):
            raise ValueError("prediction bounds")
    return pairs, checksum


def evaluate(parts, mode):
    screen = json.loads(Path("screen114.json").read_text())
    if set(parts) != set(screen["removed"]):
        raise ValueError("screened set mismatch")
    bank = {}
    print(mode, flush=True)
    output = {
        "stage": mode,
        "threshold": None if mode == "gate" else CUT,
        "predictions": {},
        "metrics": {},
    }
    if mode != "overlap":
        output.update(panns=SHA, gate_threshold=GATE)
    tables = {}
    for p in ["valid"] + list(parts):
        bank[p], output["predictions"][p] = read_part(
            p, screen["removed"].get(p, []), mode
        )

    def add(label, items, field, whole=False):
        by = defaultdict(lambda: np.zeros(4, dtype="int64"))
        for c, predicted in items:
            if whole:
                y, z = np.array([bool(c.events[field])]), np.array([bool(predicted)])
            else:
                y, z = wins(c.events[field], c.samples), wins(predicted, c.samples)
            by[c.group] += counts(y, z)
        tables[label] = np.stack(list(by.values())).tolist()
        r = report(tables[label])
        output["metrics"][label] = r
        print(label, r["tp"], r["fp"], r["fn"], r["precision"], r["recall"], flush=True)

    add("barkopedia_dev", bank["valid"], "broad")
    if "play" in bank:
        add("play_broad", bank["play"], "broad")
        add("play_without_pant", bank["play"], "vocal")
        add("play_bark", bank["play"], "Bark/yelp")
    if "event" in bank:
        add("field_positive_files", bank["event"], "poly")
        if "background" in bank:
            all_field = bank["event"] + bank["background"]
            add("field_all", all_field, "poly")
            add("field_mono", all_field, "mono")
            add("field_recording", all_field, "poly", True)
            bg = bank["background"]
            bursts = sum(len(v) for _, v in bg)
            hours = sum(c.samples for c, _ in bg) / 57600000
            output["background"] = {
                "files": len(bg),
                "files_hit": sum(bool(v) for _, v in bg),
                "bursts": bursts,
                "bursts_per_hour": round(bursts / hours, 4),
            }
    if "animals" in bank:
        add("animals_recording", bank["animals"], "dog", True)
        output["animals_negative_tags"] = animal_errors(
            [(c, {"hit": bool(ev)}) for c, ev in bank["animals"]]
        )
        bark = [bool(ev) for c, ev in bank["animals"] if c.events["bark"]]
        output["bark_clips"] = {"total": len(bark), "hit": sum(bark)}
    return output, tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument(
        "--mode", choices=["overlap", "gate", "raw", "isolated"], default="overlap"
    )
    args = ap.parse_args()
    info, tables = evaluate(args.parts, args.mode)
    dst = Path("out114")
    dst.mkdir(exist_ok=True)
    (dst / (args.mode + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    (dst / (args.mode + "_groups.json")).write_text(
        json.dumps(tables, separators=(",", ":")) + "\n"
    )
