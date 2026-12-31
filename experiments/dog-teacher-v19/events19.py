"""Resolve the two layers of the Cuaya et al. recordings independently.
Groups are for diagnostics only. A dog identifier can never enter a feature matrix.
"""

import csv
import io
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from files19 import checked, RES
from learning import report, save
from targets import wins, union

LABELS = [
    "Growl",
    "Whine",
    "Bark/yelp",
    "Moan",
    "Pant",
    "Cough/woof",
    "Howl",
    "Grunt",
    "Other",
    "Sneeze",
    "Shake",
    "Human",
]
LETTER = {v: chr(65 + i) for i, v in enumerate(LABELS)}
TASKS = {
    "broad": "ABCDEFGH",
    "vocal": "ABCDFGH",
    "all_dog": "ABCDEFGHIJK",
    "core": "ABCG",
    "bark": "C",
    "growl": "A",
    "pant": "E",
    "grunt": "H",
    "human": "L",
}


def sessions():
    with checked("metadata").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    clean = [
        (r["Audio_file"], int(r["ID_dog"]), float(r["Total_duration-s"])) for r in rows
    ]
    if len(set(r[0] for r in clean)) != 30 or len(set(r[1] for r in clean)) != 17:
        raise ValueError("unexpected sessions")
    return sorted(clean)


def read():
    out = []
    with zipfile.ZipFile(checked("annotations")) as z:
        for f, d, sec in sessions():
            stem = Path(f).stem

            def rows(layer, ext):
                name = f"04 Annotations/{layer}Layer/{stem}.Table" + ext
                if z.getinfo(name).file_size > 500000:
                    raise ValueError("annotation file too long")
                return csv.DictReader(
                    io.StringIO(z.read(name).decode("utf-8-sig")), delimiter="\t"
                )

            a = []
            for row in rows("First", ".1.selections.txt"):
                kind = row["Annotation"].strip() or "?"
                if kind not in set(LETTER.values()) | {"?"}:
                    raise ValueError("bad initial label")
                a.append(
                    (float(row["Begin Time (s)"]), float(row["End Time (s)"]), kind)
                )
            b = []
            for row in rows("Second", ""):
                kind = LETTER[row["text"].strip()]
                if row["tier"] != ("noise" if kind == "L" else "calls"):
                    raise ValueError("tier mismatch")
                b.append((float(row["tmin"]), float(row["tmax"]), kind))
            if not all(0 <= l < r <= sec + 1 for l, r, k in a + b):
                raise ValueError("implausible timing")
            out.append((f, d, a, b))
    return out


def intervals(events, ids, n):
    return union([(s, min(n / 16000.0, e)) for s, e, k in events if k in ids])


def compare(lengths):
    data = read()
    if len(lengths) != len(data):
        raise ValueError("duration vector mismatch")
    blanks = np.concatenate(
        [
            wins(intervals(a, "?", n), n)
            for n, (_, _, a, b) in zip(lengths, data, strict=True)
        ]
    )
    rec = np.concatenate([np.full(len(wins([], n)), i) for i, n in enumerate(lengths)])
    totals = []
    for j in (2, 3):
        count = Counter(k for row in data for _, _, k in row[j])
        totals.append(dict(sorted(count.items())))
    out = dict(
        first_counts=totals[0],
        expert_counts=totals[1],
        untyped_windows=int(blanks.sum()),
        sessions=len(data),
        samples=sum(map(int, lengths)),
        windows=len(blanks),
        tasks={},
    )
    print(
        totals,
        len(blanks),
        int(blanks.sum()),
        round(out["samples"] / 960000, 2),
        "min",
        flush=True,
    )
    for key, kinds in TASKS.items():
        first, second = [
            np.concatenate(
                [
                    wins(intervals(row[j], kinds, n), n)
                    for n, row in zip(lengths, data, strict=True)
                ]
            )
            for j in (2, 3)
        ]
        q = report(second[~blanks], first[~blanks])
        assert (q["fp"] + q["fn"]) == int(((first != second) & ~blanks).sum())
        out["tasks"][key] = dict(
            codes=kinds,
            initial_against_reviewed=q,
            sessions_with_disagreement=int(len(set(rec[(first != second) & ~blanks]))),
            ambiguous_initial_positive=int(first[blanks].sum()),
            ambiguous_reviewed_positive=int(second[blanks].sum()),
            all_if_blank_ignored=report(second, first),
        )
        print(
            key,
            q["tp"],
            q["fp"],
            q["fn"],
            "P R F1",
            *[round(q[k] * 100, 2) for k in ("precision", "recall", "f1")],
            flush=True,
        )
    save(out, RES / "comparison19.json")
    return out


if __name__ == "__main__":
    from cache11 import index

    compare([n for _, n, a, b in index("play")["files"]])
