"""Count improvements on each run's fixed training panel at logged checkpoints."""

import argparse

import numpy as np
from audio4 import R, dump, loadjson


def summarize():
    out = {}
    for key, prefix in (("waveform", ""), ("spectrum", "spectrum_"), ("peak", "peak_")):
        records = loadjson(R / (prefix + "evolution.json"))
        cfg = loadjson(R / (prefix + "search_counts.json"))
        assert len(records) == cfg["runs"]
        for item in records:
            assert [q[0] for q in item["trace"]] == list(
                range(0, cfg["generations"] + 1, cfg["audit_period"])
            )
        a = np.array([[q[2] for q in item["trace"]] for item in records])
        assert np.all(np.diff(a, axis=1) >= 0)
        assert cfg["proposal_evaluations"] == len(records) * (
            cfg["initial"] + cfg["generations"] * cfg["per_generation"]
        )
        out[key] = {
            "runs": len(records),
            "attempts": cfg["proposal_evaluations"],
            "still_improved_after": {
                str(g): int((a[:, -1] > a[:, g // cfg["audit_period"]]).sum())
                for g in [0, 1000, 2000, 2500, 2800]
            },
        }
    out["total"] = {
        "runs": sum(v["runs"] for v in out.values()),
        "attempts": sum(v["attempts"] for v in out.values()),
        "still_improved_after": {
            k: sum(v["still_improved_after"][k] for v in out.values())
            for k in out["peak"]["still_improved_after"]
        },
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    stats = summarize()
    if parser.parse_args().check:
        assert stats == loadjson(R / "progress.json")
    else:
        dump(R / "progress.json", stats)
    print(stats["total"])
