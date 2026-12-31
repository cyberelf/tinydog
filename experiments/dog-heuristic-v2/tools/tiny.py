"""Select directly compiled arithmetic expressions including their own threshold."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audio4 import R, dump, loadjson
from checks import probes
from compile_gp import measure
from dsp import raw, waves
from emit import render
from prepare6 import index
from runtime import probe_idx
from trial import assess, tier_sort
from windows import evaluate


def main():
    pool = loadjson(R / "features.json")["sets"]["tiny"]
    peak = loadjson(R / "peak_features.json")["tiny"]
    pool += [a for a in peak if a["tree"] not in [b["tree"] for b in pool]]
    data = [(waves(k), index(k)["right"]) for k in ("valid", "cal")]
    data.append((raw(probes().reshape(-1, 8000)), probe_idx()["right"]))
    scored = []
    for i, a in enumerate(pool):
        cfg = {"type": "formula", "tree": a["tree"]}
        va, ca, pr = [evaluate(x, r, cfg) for x, r in data]
        m = assess(va, ca, pr)
        scored.append(dict(m, id=i, formula=a["formula"], cfg=cfg))

    def build(m):
        dest = Path("try_tiny") / str(m["id"])
        state = render(dest, m["cfg"], m["threshold"], m["home_threshold"])
        size = measure(dest)
        m.update(bytes=size["bytes"], stack_upper=size["stack_upper"], state=state)
        return m

    with ThreadPoolExecutor(max_workers=3) as tp:
        list(tp.map(build, [t for t in scored if t["passed"]]))
    dump(R / "tiny_search.json", scored)
    eligible = [
        m
        for m in scored
        if m.get("bytes", 999) > 0 and m.get("bytes", 999) <= 256 and m["passed"]
    ]
    print(
        len(pool),
        "considered",
        sum(t["passed"] for t in scored),
        "passed synthetic",
        len(eligible),
        "fit",
    )
    for group in tier_sort(eligible):
        s = min(group, key=lambda m: m["bytes"])
        dump(Path("picked_tiny.json"), s)
        print(
            "tiny selected", s["bytes"], s["formula"], s["valid"]["f1"], s["cal"]["f1"]
        )
        return
    for m in sorted(scored, key=lambda m: -m["utility"])[:12]:
        print(m["formula"], m["threshold"], m["probes"], m.get("bytes"))
    raise ValueError("no tiny fit")


if __name__ == "__main__":
    main()
