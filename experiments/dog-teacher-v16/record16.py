"""Use the same folds throughout. Save only changed decision indices against public V14."""

import json
from pathlib import Path
import numpy as np
from aggregate14 import evaluate, fold_data, FILE, TIME
from gated15 import PRESENCE, REFERENCE
from learn13 import truth
from learning import report, save
from paired16 import rows, flips, delta, check
from voicegate13 import estimate


def read(root, ref):
    d = json.loads((root / "results" / (ref[0] + ".json")).read_text())
    for k in ref[1:]:
        d = d[k]
    return d


class Record:
    def __init__(self, root):
        self.root = root
        self.out = {}

    def put(self, p, tag, z, ref):
        actual, prior, digest = rows(p)
        good = np.isfinite(z)
        mask = truth(p, "dog" if p == "weak" else "broad")[good]
        pred = z[good] >= 0
        if not np.array_equal(actual, mask) or report(mask, pred) != read(
            self.root, ref
        ):
            raise ValueError((p, tag))
        table = self.out.setdefault(
            p, dict(sha256=digest, rows=len(actual), changes={})
        )
        after = pred.astype(int).tolist()
        table["changes"][tag] = dict(
            source=ref,
            flip=delta(actual, prior, after),
            change=flips(actual, prior, after),
        )

    def voice(self, tag, file, scene=(), local=(), key="conditional_soft"):
        bank = {}
        estimate(PRESENCE + list(scene), REFERENCE + list(local), capture=bank)
        self.put(
            "valid",
            tag,
            bank[key].mean(0),
            [file, "options", tag + "_" + key, "estimate", "oof"],
        )

    def home(self, file, tag, key="conditional_bounded"):
        d = read(self.root, [file])
        bank = {}
        fields = fold_data()
        scene = d["scene_inputs"] if tag in ("scene", "both") else FILE
        local = d["timing_inputs"] if tag in ("timing", "both") else TIME
        evaluate(scene, local, fields, capture=bank)
        a, b, _ = bank[key]
        for p, z in (("cal", a), ("weak", np.maximum.reduceat(b, fields[5]))):
            self.put(
                p, file + "_" + tag + "_" + key, z, [file, "rules", tag + "_" + key, p]
            )

    def finish(self):
        save(self.out, self.root / "results/paired.json")
        check(self.root)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    out = Record(root)
    out.voice("tag16_broad", "broad16", ["tag16_broad"])
    for tag in ["a12", "a23", "a32"]:
        out.voice(tag, "voicetaps16", ["v16_" + tag], ["b16_" + tag])
    out.home("hometaps16", "both")
    out.home("hometaps16", "scene", "near_guard")
    out.home("hometaps16", "base", "near_guard")
    out.finish()
