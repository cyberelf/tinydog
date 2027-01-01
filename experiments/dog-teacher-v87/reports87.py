"""Cross-check the integrated defaults with the development records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(v, k):
    base = next(
        p
        for p in [ROOT.parent / f"dog-teacher-v{v}", ROOT.parent / f"v{v}"]
        if p.is_dir()
    )
    return json.loads((base / "results" / (k + ".json")).read_text())


def check():
    f = read(87, "folds87")
    assert f["voice"] == read(76, "valid76")["either"]["metrics"]
    old = read(86, "changes86")
    for p in ("history", "weak", "cal"):
        d = old[p]["tags_confident_1"]
        if p == "weak":
            assert (
                d["false_windows"] == f[p]["false_windows"]
                and d["miss"] == f[p]["fn"]
                and d["false_files"] == f[p]["fp"]
            )
        else:
            assert all(d[k] == f[p][k] for k in ["tp", "fp", "fn"])
    assert read(87, "rule87")["home"] == dict(
        cut=read(78, "cuts78")["a"]["final"]["balance"], veto=-1.5
    )
    for b, n, t in [("voice", 1903, 12), ("home", 11168, 19)]:
        cli = read(87, "cli87")[b]
        assert (
            cli["short"] == 1
            and cli["long"] == 23
            and cli["extra"] == 1
            and cli["flips"] == 0
        )
        for step, count in (("replay", n), ("single", t)):
            r = read(87, b + "_" + step + "87")
            assert r["flips"] == 0 and r["windows"] == count
    print("V87 verified original development artifacts and inference tests")


if __name__ == "__main__":
    check()
