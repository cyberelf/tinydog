"""Post-hoc notification simulation. Keep the raw detections available for separate scoring."""

import json
from pathlib import Path

from event_metrics import aggregate, per_clip
from events import merge

ROOT = Path(__file__).resolve().parent


def notifications(events, gate=None):
    selected = (
        events
        if gate is None
        else [(a, b) for a, b in events if any(s <= (a + b) * 0.5 < e for s, e in gate)]
    )
    return merge(selected, 0.25)


def simulate(part):
    direct = []
    gated = []
    key = "joint9" if part == "fresh" else "vocal8"
    for row in json.loads((ROOT / "local" / f"{part}.json").read_text()):
        n, ref, p = row["samples"], row["reference"], row["predictions"]
        for counts, gate in [(direct, None), (gated, p[key])]:
            iv = notifications(p["confirmed"], gate)
            counts.append(per_clip(n, ref, iv))
    return dict(join250=aggregate(direct), gated250=aggregate(gated))


if __name__ == "__main__":
    result = {p: simulate(p) for p in ["fresh", "test"]}
    for part, models in result.items():
        for key, v in models.items():
            print(
                part,
                key,
                [v[h]["tp"] for h in ("events30", "events50")],
                [round(v[h]["f1"], 4) for h in ["events30", "events50"]],
                v["negative_files_with_alert"],
                v["alerts_in_negative_files"],
                v["files_missed"],
            )
    (ROOT / "results" / "notifications.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
