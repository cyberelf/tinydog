"""Record a development-only comparison. This command cannot score a test recording."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import seal12 as previous
from assets13 import FILES
from audio4 import digest
from factor13 import evaluate, fold_data
from fit12 import boundaries
from learn13 import RES, ROOT, read, truth
from learning import save
from run13 import required, resources
from voicegate13 import estimate

FROZEN = ROOT / "frozen.json"
BRANCH = ("round13", "wide13")
VOICE = "gated13"


def roots(v8=None, v10=None):
    return previous.roots(v8, v10) | {"v13": ROOT}


def select():
    rooms = {k: read(k) for k in BRANCH}
    winner = max(rooms, key=lambda k: rooms[k]["rules"][rooms[k]["primary"]]["rank"])
    room = rooms[winner]
    gate = read(VOICE)
    name = gate["primary"]
    if room["primary"] != "both_conditional_guard" or name != "lean_conditional_soft":
        raise ValueError("new primary requires an explicit comparison set")
    return winner, room, gate


def decisions():
    winner, room, vocal = select()
    h = room["rules"][room["primary"]]
    b = vocal["options"][vocal["primary"]]
    bank = {}
    fields = fold_data()
    result = evaluate(room["scene_inputs"], room["timing_inputs"], fields, capture=bank)
    pos = room["primary"].split("_", 1)[1]
    if result[pos] != h:
        raise ValueError("household fold reproduction")
    z, t, _ = bank[pos]
    cy, wy, y, g, hw, ss, *_ = fields
    votes = {}
    vr = b["rule"]
    r = estimate(vr["scene"], vr["local"], capture=votes)
    tag = vocal["primary"].split("_", 1)[1]
    if r[tag] != b:
        raise ValueError("vocal fold reproduction")
    pred = votes[tag].mean(0)
    v = truth("valid")
    paths = []
    for p, gold, score, group in [
        ("cal", y, z, g),
        ("valid", v, pred, boundaries("valid")[0]),
        ("weak", wy, np.maximum.reduceat(t, ss), np.arange(len(wy))),
    ]:
        file = RES / (p + "_oof.csv")
        paths.append(file)
        with file.open("w", newline="") as f:
            rows = csv.writer(f, lineterminator="\n")
            rows.writerow(
                ["recording", "step", "actual", "decision", "flagged_windows"]
            )
            step = 0
            flagged = np.add.reduceat((t >= 0).astype(int), ss)
            for j, (i, a, d) in enumerate(zip(group, gold, score, strict=True)):
                if j == 0 or group[j - 1] != i:
                    step = 0
                rows.writerow(
                    [
                        int(i),
                        step,
                        int(a),
                        int(d >= 0),
                        int(flagged[i]) if p == "weak" else int(d >= 0),
                    ]
                )
                step += 1
    settings = dict(room13=h["rule"], vocal13=b["rule"])
    source = dict(room13=winner, vocal13=VOICE)
    return settings, source, paths


def signatures(rules, source, roots):
    names = set().union(*(required(r) for r in rules.values()))
    required_files = resources(names)
    for key, files in [
        ("v11", (*previous.LEGACY, "ced11")),
        ("v12", (*previous.SOURCE, "select12")),
        ("v6", previous.CODE6),
        ("v8", previous.CODE8),
        ("v10", previous.CODE10),
    ]:
        required_files.update(roots[key] / (k + ".py") for k in files)
    required_files.update(ROOT.glob("*.py"))
    required_files.update(RES / (k + ".json") for k in (*BRANCH, VOICE))
    required_files.update(roots[k] / f for k, f in previous.BACKBONES)
    record = {}
    for p in sorted(required_files):
        domain = next(k for k, d in roots.items() if p.is_relative_to(d))
        record[domain + "/" + str(p.relative_to(roots[domain]))] = digest(p)
    return record


def lock(paths):
    if FROZEN.exists():
        raise FileExistsError(FROZEN)
    rules, source, outputs = decisions()
    used = signatures(rules, source, paths)
    assets = (
        {v[0]: v[1] for v in previous.WEIGHTS.values()}
        | {"ced.safetensors": previous.CED, "flexsed.pt": previous.FLEX}
        | {f: v[1] for f, v in FILES.items()}
    )
    manifest = dict(
        created=datetime.now(timezone.utc).isoformat(),
        scope="development_only",
        primary=dict(household="room13", vocal="vocal13"),
        source=source,
        rules=rules,
        assets=assets,
        hashes=used,
        decisions={p.name: digest(p) for p in outputs},
    )
    save(manifest, FROZEN)
    print(source, "signed files", len(used), flush=True)


def locked(paths):
    meta = json.loads(FROZEN.read_text())
    for rel, h in meta["hashes"].items():
        name, p = rel.split("/", 1)
        if digest(paths[name] / p) != h:
            raise ValueError("model or code changed: " + rel)
    return meta["rules"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", type=Path)
    ap.add_argument("--v10", type=Path)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        print(decisions()[1])
    else:
        lock(roots(a.v8, a.v10))
