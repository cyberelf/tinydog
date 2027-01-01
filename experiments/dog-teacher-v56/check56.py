"""Compare matched examples and the old, unaugmented V19 baseline."""

from compare21 import describe
from fit56 import configs
from record16 import Record
from record24 import add
from select56 import RES, ROOT
from uncertainty19 import run

if __name__ == "__main__":
    cases = {k[4:]: [k] for k in configs()}
    cases["control"] = ["w19_review"]
    cases["combined"] = ["w56_clear_heard", "w56_extended_heard"]
    name = "home56"
    describe("cal", name, cases, dest=RES)
    obj = Record(ROOT)
    add(obj, "cal", name, cases)
    obj.finish()
    pairs = [
        ("cal", name + "_" + m + "_teacher" + s, name + "_" + m + "_heard" + s)
        for m in ("clear", "extended")
        for s in ("", "_single")
    ]
    run(ROOT, pairs + [("cal", "home56_baseline", "home56_combined")], "intervals56")
