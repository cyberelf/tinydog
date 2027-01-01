"""V61 recording-only ablation with species logits from a separate source."""

from check61 import compare
from pool62 import RES, ROOT
from record16 import Record
from species62 import KEYS, VIEWS
from uncertainty19 import run

if __name__ == "__main__":
    cases = {k: ["species62_" + k] for k in KEYS}
    cases["all"] = ["species62_" + k for k in VIEWS]
    obj = Record(ROOT)
    pairs = []
    for p in ["valid", "cal"]:
        compare(p, [], obj, extra=cases, dest=RES, version=62)
        pairs.extend(
            (part, "anchor", k)
            for k in cases
            for part in ([p] if p == "valid" else [p, "weak"])
        )
    obj.finish()
    run(ROOT, pairs, "intervals62")
