"""Offline integrity checks for the source-only archive. Requires Python 3.11+ and cc."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "experiments/dog-teacher-v6"
PORT = ROOT / "experiments/dog-heuristic-v2/esp32"
VARIANTS = ("tiny", "micro", "four", "eight")


def require(cond, why):
    if not cond:
        raise ValueError(why)


def verify_recent():
    for version in (7, 8):
        root = ROOT / "experiments" / f"dog-teacher-v{version}"
        subprocess.run(
            [sys.executable, root / "replay.py"], check=True, stdout=subprocess.DEVNULL
        )
        for filename in (
            ["choice.json"]
            if version == 7
            else ["choice.json", "choice8.json", "choice9.json"]
        ):
            cfg = json.loads((root / filename).read_bytes())
            for key, digest in cfg.get("sources", {}).items():
                require(
                    hashlib.sha256((root / key).read_bytes()).hexdigest() == digest, key
                )
            for key in ("choice7", "choice8", "source"):
                if key in cfg:
                    path = {
                        "choice7": "choice.json",
                        "choice8": "choice8.json",
                        "source": "precision9.py",
                    }[key]
                    require(
                        hashlib.sha256((root / path).read_bytes()).hexdigest()
                        == cfg[key],
                        path,
                    )
    data = json.loads((root / "results/metrics.json").read_bytes())
    audit = json.loads((root / "audit/summary.json").read_bytes())
    expected = {
        "fresh": (997, 18724, 1851),
        "test": (345, 3494, 1805),
        "no_known_train": (922, 17322, 1819),
    }
    for part, counts in expected.items():
        require(
            tuple(data[part][k] for k in ("files", "windows", "positives")) == counts,
            part,
        )
    for name, m in audit["models"].items():
        for k in ("tp", "fp", "fn", "tn"):
            require(
                m["without_known_train"][k]
                == data["no_known_train"]["models"][name][k],
                (name, k),
            )
    for device in ("mps", "cpu"):
        replay = json.loads((root / f"results/{device}_replay.json").read_bytes())
        require(sum(v["v6"]["windows"] for v in replay.values()) == 99, device)
        require(
            not any(k["different"] for v in replay.values() for k in v.values()), device
        )
    print("V7-V9 source locks, window replays and known-overlap controls OK")


def main():
    verify_recent()
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v10/replay.py"],
        check=True,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v11/replay11.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v12/replay12.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v13/replay13.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v14/replay14.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v15/replay15.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v23/replay23.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v28/replay28.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v35/frontier35.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v42/diagnose42.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v60/interval_check60.py", "--end", "94"],
        check=True,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v67/tail67.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v68/reports68.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v72/count72.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v75/runs75.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v78/check78.py", "--versions", "78", "80"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v81/durations81.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v84/check84.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v86/check86.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v87/reports87.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v88/check88.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v89/check89.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v90/check90.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v91/verify91.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v92/check92.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v93/check93.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v94/check94.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v102/check102.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-esp32-v1/check.py"],
        check=True,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-esp32-v2/check.py"],
        check=True,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-esp32-v3/check.py"],
        check=True,
    )
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-esp32-v4/check.py"],
        check=True,
    )
    subprocess.run([sys.executable, ROOT / "tools/score_ba.py"], check=True)
    subprocess.run([sys.executable, ROOT / "experiments/dog-esp32-v5/check.py"], check=True)
    subprocess.run([sys.executable, ROOT / "experiments/dog-esp32-v5-post/check.py"], check=True)
    subprocess.run([sys.executable, ROOT / "experiments/dog-esp32-v5-capture/check.py"], check=True)
    subprocess.run(
        [sys.executable, ROOT / "experiments/dog-teacher-v103/check103.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, ROOT / "tools/check_research.py"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for version in range(16, 95):
        if version in (38, 42, 68, 69, 72, 78, 79, 80, 81, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94):
            continue
        subprocess.run(
            [
                sys.executable,
                ROOT / "experiments/dog-teacher-v16/paired16.py",
                ROOT / f"experiments/dog-teacher-v{version}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    for tree in ("tools", "pilots", "experiments"):
        for path in (ROOT / tree).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        for path in (ROOT / tree).rglob("*.json"):
            json.loads(path.read_text(encoding="utf-8"))
    frozen = json.loads((V6 / "results/frozen.json").read_bytes())
    for name, expected in {
        **frozen["code"],
        "selection.json": frozen["selection"],
    }.items():
        require(hashlib.sha256((V6 / name).read_bytes()).hexdigest() == expected, name)
    for f in ("metrics", "second_metrics"):
        record = json.loads((V6 / "results" / (f + ".json")).read_bytes())
        for part in ("test", "fresh"):
            r = record[part]
            for name, m in r["models"].items():
                tp, fp, fn, tn = (m[k] for k in ("tp", "fp", "fn", "tn"))
                require(
                    tp + fp + fn + tn == r["windows"] and tp + fn == r["positive"],
                    (name, part),
                )
                for key, val in [
                    ("precision", tp / (tp + fp)),
                    ("recall", tp / (tp + fn)),
                    ("f1", 2 * tp / (2 * tp + fp + fn)),
                ]:
                    require(
                        math.isclose(m[key], val, abs_tol=1e-10), (f, part, name, key)
                    )
    print("Sources, JSON, V6 code lock and confusion matrices OK")
    with tempfile.TemporaryDirectory() as d:
        for variant in VARIANTS:
            target = Path(d) / variant
            src = PORT / variant
            subprocess.run(
                [
                    os.getenv("CC", "cc"),
                    "-std=c11",
                    "-O2",
                    "-DDOG_TEST_MAIN",
                    "-I",
                    src,
                    src / "dog.c",
                    PORT / "portcheck.c",
                    "-o",
                    target,
                ],
                check=True,
            )
            subprocess.run([target], check=True)
            print("H2", variant, "OK")


if __name__ == "__main__":
    main()
