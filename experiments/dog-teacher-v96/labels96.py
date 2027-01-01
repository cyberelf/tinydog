"""Compare fixed listening votes to hidden training controls, never to evaluation labels."""

import csv
import hashlib
import json
from collections import Counter

from learn13 import truth
from panel96 import ANSWERS, PANEL, RES

DIGEST = "246645314684aad0e665d4c9d2a5f70b583b1aef984d0dae6f236f66bfaf5ec1"


def data():
    if hashlib.sha256(ANSWERS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("review changed")
    with ANSWERS.open(encoding="utf8") as f:
        votes = list(csv.DictReader(f))
    chosen = json.loads(PANEL.read_text())
    if (
        hashlib.sha256(json.dumps(chosen).encode()).hexdigest()
        != json.loads((RES / "panel96.json").read_text())["digest"]
    ):
        raise ValueError("order")
    result = []
    for j, (v, (p, i)) in enumerate(zip(votes, chosen, strict=True)):
        lab = v["sound"]
        if (
            int(v["item"]) != j
            or lab not in list("bgwpnsu")
            or p not in ("strong", "supplement")
        ):
            raise ValueError("vote")
        result.append((p, i, lab, int(v["confidence"])))
    return result


def grade():
    d = data()
    ref = truth("strong", "dog")
    stats = {"answers": DIGEST}
    for p in ("strong", "supplement"):
        rows = [(int(i), k, c) for q, i, k, c in d if q == p]
        out = {"by_type": dict(Counter(k + str(c) for _, k, c in rows))}
        for key, sounds, minimum in [
            ("confident", "bgwpns", 2),
            ("all", "bgwpns", 1),
            ("voice_only", "bgwn", 1),
        ]:
            counts = Counter()
            for i, k, c in rows:
                if k not in sounds or c < minimum:
                    counts["abstained"] += 1
                    continue
                pos = k in "bgw"
                if p == "strong":
                    counts[("t" if pos == ref[i] else "f") + ("p" if pos else "n")] += 1
                else:
                    counts["vocal" if pos else "other"] += 1
            if sum(counts.values()) != len(rows):
                raise ValueError("coverage")
            out[key] = dict(counts)
            print(p, key, dict(counts), flush=True)
        stats[p] = out
    (RES / "controls96.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    grade()
