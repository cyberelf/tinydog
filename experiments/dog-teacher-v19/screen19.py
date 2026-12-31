"""Look for repeated waveforms across existing partitions before auxiliary use."""

import json
import shared14
import support14
from files19 import RES
from marks14 import PARTS, STORE
from learning import save


def check():
    shared14.RES = support14.RES = RES
    parts = list(PARTS) + ["synthetic", "domestic"]
    hits = []
    for k in range(0, len(parts), 4):
        key = "play19_group" + str(k // 4)
        shared14.scan(["play"], parts[k : k + 4], key)
        support14.assess(key)
        hits.extend(json.loads((STORE / ("support_" + key + ".json")).read_text()))
    drop = sorted(set(r["a"][1] for r in hits if r["broad"]))
    save(
        dict(compared=parts, source="play", excluded=drop, count=len(drop)),
        RES / "screen19.json",
    )
    print("excluded", len(drop))


if __name__ == "__main__":
    check()
