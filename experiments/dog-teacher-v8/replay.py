"""Standard library replay of the public window decisions, with no audio or model files."""

from pathlib import Path
from collections import Counter
import json, csv, argparse

ROOT = Path(__file__).resolve().parent


def read(part, clean=False):
    with (ROOT / "results" / (part + ".csv")).open() as f:
        r = csv.DictReader(f)
        keys = r.fieldnames[5:]
        rows = [
            {k: int(v) for k, v in row.items()}
            for row in r
            if not clean or row["known_overlap"] == "0"
        ]
    if clean == "strong":
        ids = set(
            json.loads((ROOT / "results" / "excluded_recordings.json").read_text())
        )
        rows = [row for row in rows if row["recording"] not in ids]
    cnt = Counter()
    for row in rows:
        k = row["recording"]
        if row["frame"] != cnt[k] or not all(
            row[c] in (0, 1) for c in ["truth", "known_overlap", *keys]
        ):
            raise ValueError((part, k))
        cnt[k] += 1
    return rows, keys


def score(part, clean=False):
    rows, keys = read(part, clean)
    positive = {r["recording"] for r in rows if r["truth"]}
    total = sum(r["truth"] for r in rows)
    result = {
        "files": len({r["recording"] for r in rows}),
        "groups": len({r["source"] for r in rows}),
        "windows": len(rows),
        "positives": total,
        "positive_files": len(positive),
        "models": {},
    }
    for k in keys:
        hit = [r for r in rows if r[k]]
        good = [r for r in hit if r["truth"]]
        tp = len(good)
        fp = len(hit) - tp
        fn = total - tp
        p = tp / max(1, tp + fp)
        r = tp / total
        result["models"][k] = dict(
            precision=p,
            recall=r,
            f1=2 * tp / (2 * tp + fp + fn),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=len(rows) - total - fp,
            missed_files=len(positive - {x["recording"] for x in good}),
            both95=min(p, r) >= 0.95,
        )
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--write", action="store_true")
    opt = a.parse_args()
    all_results = {}
    for part, clean in [
        ("fresh", False),
        ("fresh", True),
        ("fresh", "strong"),
        ("test", False),
    ]:
        label = "fresh_minus_known" if clean else part
        if clean == "strong":
            label = "no_known_train"
        z = score(part, clean)
        all_results[label] = z
        print(label, z["files"], "recordings", z["windows"], "windows")
        print("model          precision  recall    F1      FP    FN")
        for k, m in z["models"].items():
            print(
                f"{k:15} {m['precision']:7.2%} {m['recall']:7.2%} {m['f1']:7.2%} {m['fp']:5} {m['fn']:5}"
            )
    f = ROOT / "results" / "metrics.json"
    if opt.write:
        f.write_text(json.dumps(all_results, indent=2) + "\n")
    elif json.loads(f.read_text()) != all_results:
        raise ValueError("metrics mismatch")


if __name__ == "__main__":
    main()
