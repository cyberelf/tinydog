"""Window-level BA for TinyDog. Only recalibration needs private ESP scores and NumPy."""

import argparse
import csv
import hashlib
import json
import math
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
TABLE = ROOT / "docs/balanced-accuracy.csv"
DEV = ("valid", "cal")
REPLAY = ("test", "fresh", "anonymous72")
TOTALS = {  # positive, negative windows
    "valid": (908, 995),
    "cal": (851, 10242),
    "test": (1805, 1689),
    "fresh": (1851, 16873),
    "anonymous72": (1069, 11487),
    "field_all": (2723, 82233),
}
COUNTS = ("tp", "fp", "fn", "tn")


@cache
def read(path):
    return json.loads(path.read_bytes())


def teacher(v):
    return EXP / f"dog-teacher-v{v}" / "results"


def models():
    for version in range(1, 5):
        directory = EXP / f"dog-esp32-v{version}" / "results"
        frozen = read(directory / "frozen.json")
        for name, cfg in frozen["models"].items():
            if name == "home":
                parts, cut = ("cal", "fresh", "anonymous72"), cfg["cuts"]["cal"]
            elif name == "voice":
                parts, cut = ("valid", "test"), cfg["cuts"]["valid"]
            else:
                parts, cut = DEV + REPLAY, cfg["common"]
            yield f"ESP{version}-{name}", directory, name, cfg["name"], parts, cut


@cache
def truth(part):
    import numpy as np

    if part == "anonymous72":
        rows = read(teacher(72) / "anonymous72.json")
        labels = [v for r in rows if r["keep"] for v in r["truth"]]
    else:
        if part in DEV:
            path, col = teacher(14) / f"{part}_fold14.csv", "actual"
        else:
            path, col = teacher(12) / f"{part}.csv", "truth"
        with path.open() as f:
            labels = [r[col] for r in csv.DictReader(f)]
    y = np.asarray(labels) == "1"
    if set(labels) != {"0", "1"} or (int(y.sum()), int((~y).sum())) != TOTALS[part]:
        raise ValueError(f"Unexpected labels for {part}")
    return y


@cache
def hashes(directory):
    return {
        fn: digest
        for digest, fn in (
            line.split(maxsplit=1)
            for line in (directory / "SHA256SUMS").read_text().splitlines()
            if line.strip()
        )
    }


def scores(root, directory, stem, part):
    import numpy as np

    archive = root / directory.parent.name
    fn = f"scores/{stem}_scores_{part}.npy"
    path = archive / fn
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes(archive)[fn]:
        raise ValueError(f"Score digest mismatch for {path}")
    z = np.load(path, allow_pickle=False)
    y = truth(part)
    if z.shape != y.shape or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError(f"Invalid scores in {path}")
    return z, y


def best_cut(pairs):
    """Maximize equal-domain BA using exact integer weights and inclusive cuts."""
    import numpy as np

    cuts = np.unique(np.concatenate([z for z, y in pairs]))
    cuts = np.append(cuts, np.nextafter(cuts[-1], np.float32(np.inf)))
    classes = [(np.sort(z[y]), np.sort(z[~y])) for z, y in pairs]
    scale = math.lcm(*(len(c) for p in classes for c in p))
    if not scale:
        raise ValueError("BA requires both classes in each domain")
    objective = np.zeros(len(cuts), dtype=np.int64)
    for pos, neg in classes:
        # All scores tied at a cut are accepted together. BA = (1 + TPR - FPR) / 2.
        objective += np.searchsorted(neg, cuts) * (scale // len(neg))
        objective -= np.searchsorted(pos, cuts) * (scale // len(pos))
    i = np.flatnonzero(objective == objective.max())[-1]
    # Center the cut inside its gap to reduce sensitivity to float roundoff.
    cut = float(cuts[i])
    if 0 < i < len(cuts) - 1:
        mid = float(np.float32((cut + float(cuts[i - 1])) / 2))
        if mid > cuts[i - 1]:
            cut = mid
    return cut, (1 + int(objective[i]) / (scale * len(pairs))) / 2


def freeze(root):
    """Read only the two development splits. Use one cut for all eligible splits."""
    chosen = {}
    for key, directory, name, stem, parts, old in models():
        pairs = [scores(root, directory, stem, s) for s in DEV if s in parts]
        cut, ba = best_cut(pairs)
        chosen[key] = {"cut": cut, "dev_ba": ba}
    return chosen


def record(key, part, values, cut="", size="", rule="original"):
    pos, neg = TOTALS[part]
    tp, fp, fn = [int(values[k]) for k in COUNTS[:3]]
    tn = int(values.get("tn", neg - fp))
    if min(tp, fp, fn, tn) < 0 or (tp + fn, tn + fp) != (pos, neg):
        raise ValueError(f"Counts disagree with {part} for {key}")
    tpr, tnr = tp / pos, tn / neg
    return {
        "model": key,
        "rule": rule,
        "split": part,
        "model_bytes": str(size),
        "threshold": str(cut),
        "tp": str(tp),
        "fp": str(fp),
        "fn": str(fn),
        "tn": str(tn),
        "ba_pct": f"{50 * (tpr + tnr):.6f}",
        "recall_pct": f"{100 * tpr:.6f}",
        "specificity_pct": f"{100 * tnr:.6f}",
        "fpr_pct": f"{100 * fp / neg:.6f}",
        "precision_pct": f"{100 * tp / (tp + fp):.6f}" if tp + fp else "",
        "f1_pct": f"{200 * tp / (pos + tp + fp):.6f}",
    }


def references():
    early = read(teacher(12) / "metrics.json")
    later = read(teacher(88) / "metrics88.json")
    for part in ("test", "fresh"):
        first = "vocal11" if part == "test" else "room11"
        for key, name in [
            ("V11", first),
            ("V11-unified", "unified11"),
            ("V12-common", "common12"),
        ]:
            yield record(key, part, early[part]["metrics"][name]["windows"])
        for key, data in later[part].items():
            yield record(key.upper(), part, data["windows"])
        cascade = read(EXP / "dog-cascade-v1/results/metrics.json")[part]["networks"]
        for net, mode in [
            ("accuracy", "base"),
            ("accuracy", "mel_990"),
            ("accuracy", "raw_1000"),
            ("adapted", "mel_fused"),
        ]:
            yield record(f"Cascade-{net}-{mode}", part, cascade[net][mode])
        old = read(EXP / "dog-heuristic-v2/results/metrics.json")[part]["metrics"]
        yield record("H2-micro", part, old["micro"], old["micro"]["threshold"])
    yield record(
        "V12",
        "anonymous72",
        read(teacher(84) / "metrics84.json")["models"]["old"]["metrics"],
    )
    strict = read(teacher(72) / "metrics72.json")["strict"]["models"]
    for v in ("67", "68"):
        yield record("V" + v, "anonymous72", strict["home" + v])
    yield record(
        "V100-both_trust",
        "valid",
        read(teacher(100) / "temporal_metrics100.json")["both_trust"]["windows"],
    )
    report = read(teacher(114) / "report.json")
    for part, dataset in [("valid", "barkopedia_dev"), ("field_all", "field_all")]:
        for label, threshold in report["cuts"].items():
            yield record(
                "V114-" + label, part, report["metrics"][dataset][label], threshold
            )
        for label in ("overlap", "gate", "raw", "isolated"):
            data = read(teacher(114) / (label + ".json"))
            yield record(
                "V114-" + label, part, data["metrics"][dataset], data["threshold"] or ""
            )


def count(z, y, cut):
    predicted = z >= cut
    tp, fp = int(predicted[y].sum()), int(predicted[~y].sum())
    return {"tp": tp, "fp": fp, "fn": int(y.sum()) - tp, "tn": int((~y).sum()) - fp}


def rows(root=None):
    # Freeze every model before loading any historical test scores.
    if root:
        lock = freeze(root)
    else:
        # Without private scores only the archived tuned counts can be verified arithmetically.
        with TABLE.open() as f:
            saved = {
                (x["model"], x["split"]): x
                for x in csv.DictReader(f)
                if x["rule"] == "dev_ba"
            }
    yield from references()
    for key, directory, name, stem, parts, old in models():
        size = read(directory / "resources.json")[name]["model"]
        original = read(directory / "report.json")[name]
        mode = "preset" if name in ("voice", "home") else "common"
        cut = lock[key]["cut"] if root else float(saved[key, parts[0]]["threshold"])
        dev = []
        for s in parts:
            base = original[s][mode]["windows"]
            yield record(key, s, base, old, size)
            if root:
                z, y = scores(root, directory, stem, s)
                if count(z, y, old) != {k: base[k] for k in COUNTS}:
                    raise ValueError(f"Original replay mismatch for {key} {s}")
                new = count(z, y, cut)
            else:
                new = saved[key, s]
            row = record(key, s, new, cut, size, "dev_ba")
            if s in DEV:
                dev.append(float(row["ba_pct"]) / 100)
            yield row
        if root and not math.isclose(
            sum(dev) / len(dev), lock[key]["dev_ba"], abs_tol=1e-8
        ):
            raise ValueError(f"Selected cut changed on replay for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-root",
        type=Path,
        help="folder containing dog-esp32-v*/scores and their SHA256SUMS",
    )
    parser.add_argument(
        "--csv", action="store_true", help="write the full regenerated table to stdout"
    )
    args = parser.parse_args()
    if args.csv and not args.scores_root:
        parser.error("--csv requires --scores-root")
    results = list(rows(args.scores_root))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    else:
        with TABLE.open() as f:
            if list(csv.DictReader(f)) != results:
                raise ValueError("BA table mismatch")
        source = "full score replay" if args.scores_root else "archived counts"
        print(f"Window BA OK ({len(results)} rows, {source})")


if __name__ == "__main__":
    main()
