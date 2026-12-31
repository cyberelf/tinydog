"""Additional DogSpeak draws. Never move a dog between development and evaluation."""

import csv
import hashlib
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch import DS, fetch, listing

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def plan():
    base = list(csv.DictReader((R / "sources.csv").open()))
    folds = {
        r["group"]: int(r["split"])
        for r in base
        if r["db"] == DS and r["split"] != "excluded"
    }
    seen = {r["path"] for r in base}
    rng = random.Random(4682)
    all_files = defaultdict(list)
    for p in sorted(listing(DS, "all.json")):
        if p.endswith(".wav") and p not in seen:
            g = "dog_" + re.search(r"_dog_(\d+)", p).group(1)
            all_files[g].append(p)
    picks = []
    for g in sorted(all_files):
        items = all_files[g]
        rng.shuffle(items)
        picks.extend((p, g, folds[g]) for p in items[: (20 if folds[g] < 0 else 36)])
    rng.shuffle(picks)
    return picks


if __name__ == "__main__":
    dest = R / "more.csv"
    if dest.exists():
        meta = list(csv.DictReader(dest.open()))
        picks = [(r["path"], r["group"], int(r["split"])) for r in meta]
    else:
        picks = plan()
    print(len(picks), Counter(r[2] for r in picks), flush=True)
    values = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        tasks = {pool.submit(fetch, (DS, p)): p for p, _, _ in picks}
        for j, f in enumerate(as_completed(tasks)):
            try:
                values[tasks[f]] = hashlib.sha256(f.result().read_bytes()).hexdigest()
            except (OSError, RuntimeError) as e:
                print("unavailable", tasks[f], str(e)[:80], flush=True)
            if j % 200 == 0:
                print(j, time.strftime("%T"), flush=True)
    if dest.exists():
        for r in meta:
            assert values[r["path"]] == r["sha256"]
    else:
        with dest.open("w") as f:
            w = csv.writer(f)
            w.writerow(["path", "group", "split", "sha256"])
            w.writerows([p, g, s, values[p]] for p, g, s in picks if p in values)
    print(len(values))
