"""Offline consistency checks for the V14 development comparison."""

import csv
from pathlib import Path

from auditcheck14 import audit, read

RES = Path(__file__).resolve().parent / "results"


def require(ok, k):
    if not ok:
        raise ValueError("mismatch " + str(k))


def metric(y, q):
    tp = sum(a * b for a, b in zip(y, q, strict=True))
    fp = sum(q) - tp
    fn = sum(y) - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=p,
        recall=r,
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        achieved=min(p, r) >= 0.95,
    )


def rows(p, n, m):
    y = []
    z = []
    prev = -1
    with (RES / (p + "_fold14.csv")).open() as fp:
        data = csv.reader(fp)
        require(next(data) == ["recording", "step", "actual", "decision"], p)
        for rec, step, a, q in data:
            i, t, a, q = map(int, (rec, step, a, q))
            if i != prev:
                require(i == prev + 1, p)
                prev = i
                cur = 0
            require(cur == t and a in (0, 1) and q in (0, 1), p)
            cur += 1
            y.append(a)
            z.append(q)
    require(prev + 1 == n and len(y) == m, p)
    return metric(y, z)


def compare(r, expected, name):
    for k, v in r.items():
        if type(v) is float:
            require(abs(v - expected[k]) < 1.0e-12, name + k)
        else:
            require(v == expected[k], name + k)
    print(
        name,
        "P %.2f%% R %.2f%% F1 %.2f%%"
        % (100 * r["precision"], 100 * r["recall"], 100 * r["f1"]),
    )


def main():
    audit()
    q = read("minimal14")
    require(q["linked_folds"] and q["primary"] == "timing_conditional_bounded", "folds")
    r = q["rules"][q["primary"]]
    for p, n, m in (("cal", 587, 11093), ("weak", 1201, 1201)):
        compare(rows(p, n, m), r[p], "V14 development " + p)
    s = read("check200")
    compare(
        rows("valid", 200, 1903),
        s["options"][s["primary"]]["estimate"]["oof"],
        "V14 development valid",
    )
    d = read("edge14")["options"]
    require(d["base"]["cal"] == r["cal"], "boundary reference")
    for k, x in d.items():
        u = x["change"]
        require(x["cal"]["fp"] == r["cal"]["fp"] + u["incorrect_fp"] - u["fixed_fp"], k)
        require(x["cal"]["fn"] == r["cal"]["fn"] + u["incorrect_fn"] - u["fixed_fn"], k)
    for name, eq in (("syntypes14", "w14_sim"), ("realtypes14", "w14_all")):
        info = read(name)[eq]
        groups = info["groups"]
        require(
            sum(groups[k]["errors"] for k in ("edge_other", "far_other", "whole_other"))
            == info["oof"]["fp"],
            name,
        )
        require(
            sum(groups[k]["errors"] for k in ("under_350ms", "over_350ms"))
            == info["oof"]["fn"],
            name,
        )


if __name__ == "__main__":
    main()
