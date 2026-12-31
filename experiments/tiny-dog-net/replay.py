"""Optional emulator test. Run from scratch after prepare.py to generate a separate ESP-IDF replay project."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from common import RESULTS, ROOT
from prepare import center, wave


def main():
    rows = list(csv.DictReader((RESULTS / "windows.csv").open()))
    ref = np.load(RESULTS / "test_outputs.npz")
    name = json.loads((RESULTS / "selection.json").read_text())["chosen"]
    rng = np.random.default_rng(6242)
    idx = ref["windows"]
    buckets = [(tag, 5) for tag in ["dog", "dog_noise", "background"]]
    picks = [
        int(rng.choice([j for j, i in enumerate(idx) if rows[i]["breed"] == str(k)]))
        for k in range(5)
    ]
    for tag, n in buckets:
        picks.extend(
            rng.choice(
                [j for j, i in enumerate(idx) if rows[i]["tag"] == tag],
                n,
                replace=False,
            )
        )
    waves = []
    for j in picks:
        r = rows[idx[j]]
        start = int(r["offset"])
        a = wave(r["path"])
        x = center(a) if start < 0 else a[start : start + 16000]
        waves.append(np.rint(np.pad(x, (0, 16000 - len(x))) * 32768).astype(np.int16))
    folder = Path("replay-esp32")
    shutil.copytree(ROOT / "esp32", folder)
    path = folder / "main/replay.inc"

    def cpp(a):
        return "{" + ",".join(map(str, a)) + "}"

    path.write_text(
        "static const int16_t recordings[20][16000]={"
        + ",\n".join(cpp(a) for a in waves)
        + "};\n"
        + "static const int expected[20][6]={"
        + ",\n".join(cpp(a) for a in ref[name][picks])
        + "};\n"
        + "static const int numbers[20]="
        + cpp(idx[picks])
        + ";\n"
    )


if __name__ == "__main__":
    main()
    folder = Path("replay-esp32")
    p = folder / "main/main.cc"
    s = p.read_text().replace(
        "    i2s_chan_handle_t rx;",
        """    #include "replay.inc"
    for (int n=0;n<20;n++) {
        front.reset();
        for (int i=0;i<16000;i++)front.push(recordings[n][i]);
        if(!predict(runner,false))return;
        int max_err=0;
        auto *z=runner.output(0)->data.int8;
        for(int j=0;j<6;j++)max_err=std::max(max_err,abs(int(z[j])-expected[n][j]));
        ESP_LOGI(TAG,"window=%d max_error=%d output=%d,%d,%d,%d,%d,%d",numbers[n],max_err,z[0],z[1],z[2],z[3],z[4],z[5]);
    }
    front.reset();
    i2s_chan_handle_t rx;""",
    )
    p.write_text(s)
