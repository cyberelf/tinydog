"""Produce an offline, keyboard-accessible comparison of the actual window counts."""

import json

from audio4 import ROOT, R, loadjson


def main():
    programs = loadjson(ROOT / "selection.json")["programs"]
    scores = loadjson(R / "metrics.json")
    data = {}
    for k, part in scores.items():
        rows = {}
        for tag in ("tiny", "micro", "four", "eight", "fixed_micro", "h1_micro"):
            if tag not in part["metrics"]:
                continue
            row = {
                "bytes": 1021 if tag == "h1_micro" else programs[tag]["bytes"],
                "scores": [],
            }
            for suffix in ("", "_home"):
                m = part["metrics"][tag + suffix]
                row["scores"].append(
                    [round(m[key] * 100, 2) for key in ("precision", "recall", "f1")]
                    + [m["fp"], m["fn"], m.get("threshold")]
                )
            rows[tag] = row
        data[k] = {
            "rows": rows,
            **{j: part[j] for j in ("windows", "positive", "groups")},
        }
    html = (
        (ROOT / "src/chart.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
    )
    (R / "comparison.html").write_text(html)


if __name__ == "__main__":
    main()
