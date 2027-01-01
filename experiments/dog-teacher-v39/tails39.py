"""Count end-of-recording events beyond the last fully scored window.
The official window grid and every reference event are unchanged.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def inspect(p):
    if p not in ("strong", "room", "animal", "extra", "valid", "cal"):
        raise ValueError("development or training only")
    base = Path("cache10") / p
    files = json.loads((base / "manifest.json").read_text())["files"]
    refs = json.loads((base / "supervision.json").read_text())
    out = Counter()
    for (_, n, _, _), r in zip(files, refs, strict=True):
        last = 1.0 + max(0, (n - 16000) // 8000) * 0.5
        out["files"] += 1
        out["files_with_tail"] += n > last * 16000
        events = r["broad"]
        miss = 0
        for a, b in events:
            if b <= a:
                raise ValueError("duration")
            out["events"] += 1
            miss += a >= last
            out["events_past_end"] += a >= last
            out["events_cut_off"] += a < last < b
            out["events_beyond_pcm"] += a >= n / 16000.0
        out["positive_files"] += bool(events)
        out["positive_files_without_positive_window"] += bool(events) and miss == len(
            events
        )
    return dict(out)


if __name__ == "__main__":
    d = {p: inspect(p) for p in ("strong", "room", "animal", "extra", "valid", "cal")}
    print(json.dumps(d, indent=2))
    (ROOT / "results" / "tails39.json").write_text(json.dumps(d, indent=2) + "\n")
