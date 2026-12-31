"""Recheck the local release without downloading audio or running the encoder."""

import ast

import numpy as np
from duration import report as duration
from frontend import PEAK, VARIANTS, process
from stats import BASE, CONTROL, HERE, digest, ranking, read_json, summarize


def tests():
    rng = np.random.default_rng(5)
    for n in (1, 334, 512, 15497, 16789):
        for a in (
            np.zeros(n, dtype="f"),
            np.clip(rng.normal(size=n) * 0.035, -1, 1).astype("f"),
        ):
            before = a.copy()
            for v in VARIANTS:
                z = process(a, v)
                assert len(z) == n and z.dtype == np.float32 and np.isfinite(z).all()
                if not a.any() or v == "raw":
                    np.testing.assert_array_equal(z, a)
                if v in ("peak", "rms", "chain", "agc"):
                    assert abs(z).max() <= PEAK + 1e-6
            np.testing.assert_array_equal(a, before)
    x = np.full(16000, 0.08, dtype="f")
    assert np.isclose(np.sqrt((process(x, "rms") ** 2).mean()), 10 ** (-23 / 20))
    for bad in [[], [float("nan")], [[0, 0]]]:
        try:
            process(bad, "rms")
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


def verify():
    tests()
    dest = HERE / "scores"
    for root in (BASE, HERE):
        for line in (root / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            assert digest(root / name) == expected, name
    protocol = read_json(HERE / "protocol.json")
    old = HERE / "archive/frontend_original.txt"
    assert protocol["frontend_sha256"] == digest(old)
    assert ast.dump(ast.parse(old.read_text())) == ast.dump(
        ast.parse((HERE / "frontend.py").read_text())
    )
    chosen = read_json(dest / "selection.json")
    assert chosen["frozen_utc"] > protocol["created_utc"]
    for k, value in ranking(dest).items():
        assert chosen[k] == value
    decisions = 0
    for part in ["valid", "test", "cal"]:
        assert not any(read_json(dest / (part + "_control.json"))["flips"].values())
        d = summarize(dest, part)
        assert d == read_json(dest / (part + "_report.json"))
        decisions += sum(len(m) * d["windows"] for m in d["metrics"].values())
        if part != "cal":
            report = duration(part, dest)
            assert report == read_json(dest / (part + "_duration.json"))
            for k in CONTROL:
                for v in ("raw", "rms"):
                    assert (
                        sum(
                            bucket["missed"][v]
                            for bucket in report[k]["duration"].values()
                        )
                        == d["metrics"][k][v]["fn"]
                    )
        print(part, d["files"], d["windows"], "OK")
    print("Verified", decisions, "decisions including mixtures")


if __name__ == "__main__":
    verify()
