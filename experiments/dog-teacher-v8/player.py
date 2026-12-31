"""Build a local-only audition page from a small, non-musical review subset.

Requires the original recordings, but neither network calls nor a model. Do not publish the output.
"""

import csv, io, base64, json, argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from prep import anno, home
from audio4 import signal

ROOT = Path(__file__).resolve().parent
SELECTED = [
    16,
    0,
    24,
    36,
    2,
    32,
    23,
    15,
    54,
    19,
    17,
    11,
    25,
    28,
    29,
    34,
    10,
    12,
    57,
    39,
    58,
    60,
    61,
    62,
]


def build(path):
    audit = list(csv.DictReader((ROOT / "audit" / "review.csv").open()))
    chosen = {int(z["id"]): z for z in audit if int(z["id"]) in SELECTED}
    names = {v["path"]: i for i, v in chosen.items()}
    waves = {}
    for kind in ["fresh", "real"]:
        for k, w in home(kind):
            if k in names:
                waves[names[k]] = w
    events = {p: anno(p) for p in ("test", "cal", "fresh")}
    examples = []
    for i in SELECTED:
        row = chosen[i]
        w = signal(row["path"]) if row["split"] == "test" else waves[i]
        dst = io.BytesIO()
        sf.write(dst, w, 16000, format="WAV", subtype="PCM_16")
        audio = base64.b64encode(dst.getvalue()).decode("ascii")
        amp = np.array([abs(slice_).max() for slice_ in np.array_split(w, 600)])
        examples.append(
            dict(
                row=row,
                audio=audio,
                trace=np.round(amp / max(amp.max(), 0.000001) * 48, 2).tolist(),
                events=events[row["split"]][Path(row["path"]).name],
            )
        )
    html = (ROOT / "listen.template.html").read_text()
    path.write_text(
        html.replace(
            "__CLIPS__",
            json.dumps(examples, ensure_ascii=False).replace("<", "\\u003c"),
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    build(ap.parse_args().output)
