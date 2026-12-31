"""Build a self-contained chart from the recorded confusion matrices."""

import json

from audio4 import ROOT, R, loadjson


def make():
    scores = loadjson(R / "metrics.json")
    model = loadjson(ROOT / "selection.json")["programs"]
    rows = [
        ("peak", "峰值公式"),
        ("evo_nano", "时域进化"),
        ("evo_micro", "时域进化"),
        ("micro", "时域主版"),
        ("four", "频谱规则"),
        ("evo_eight", "频谱进化"),
        ("full", "频谱规则"),
        ("v5", "V5 教师"),
    ]
    if "v5" not in scores["test"]["metrics"]:
        rows = rows[:-1]
    data = {}
    for key, part in scores.items():
        values = []
        for tag, label in rows:

            def stat(target, part=part):
                m = part["metrics"][target]
                return [round(100 * m[z], 2) for z in ("precision", "recall", "f1")] + [
                    m["fp"],
                    m["fn"],
                ]

            size = ROOT / "stream" / tag / "esp32.json"
            b = (
                (loadjson(size)["bytes"] if size.exists() else model[tag]["bytes"])
                if tag != "v5"
                else 0
            )
            values.append(
                [tag, label, b, stat(tag), stat(tag + "_home" if tag != "v5" else tag)]
            )
        data[key] = {
            "count": part["windows"],
            "pos": part["positive"],
            "values": values,
        }
    html = (
        (ROOT / "src/chart.html")
        .read_text()
        .replace(
            "DATA_HERE", json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        )
    )
    (R / "comparison.html").write_text(html)


if __name__ == "__main__":
    make()
