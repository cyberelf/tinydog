"""Create a disposable ESP-IDF build with the V1 frontend and the frozen home model."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="New staging directory")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    base = args.root.resolve()
    dst = args.folder.resolve()
    exp = base / "experiments"
    leaf = Path(__file__).resolve().parent
    record = json.loads((exp / "dog-esp32-v5/results/frozen.json").read_text())[
        "models"
    ]["home"]
    shutil.copytree(exp / "dog-esp32-v1/esp32", dst)
    (dst / "model").mkdir()
    for fn in ("params.hpp", "dog.tflite"):
        src = base.parent / "dog-esp32-v5/profiles/home" / fn
        if (
            hashlib.sha256(src.read_bytes()).hexdigest()
            != record["sha256"][record["name"] + "/" + fn]
        ):
            raise ValueError("Unexpected V5 home profile")
        shutil.copy2(src, dst / "model")
    main_dir = dst / "main"
    for header in [
        exp / "dog-esp32-v5-post/consensus.hpp",
        leaf / "capture.hpp",
        leaf / "device.hpp",
    ]:
        shutil.copy2(header, main_dir)

    def swap(file, old, new):
        path = main_dir / file
        s = path.read_text()
        if s.count(old) != 1:
            raise ValueError("Unexpected upstream file: " + file)
        path.write_text(s.replace(old, new))

    # Use the original, unmodified detector and I2S settings. Only the staged copy changes.
    swap(
        "CMakeLists.txt",
        "esp_driver_i2s EMBED_FILES",
        "esp_driver_i2s esp_driver_uart EMBED_FILES",
    )
    swap("main.cc", '#include "head.hpp"', '#include "head.hpp"\n#include "device.hpp"')
    swap(
        "main.cc",
        "    ESP_ERROR_CHECK(i2s_channel_enable(rx));",
        """    if (!configure_recorder()) {
        ESP_LOGE(TAG, "capture test failed");
        return;
    }
    ESP_LOGI(TAG, "CAPTURE OK");
    ESP_ERROR_CHECK(i2s_channel_enable(rx));""",
    )
    swap(
        "main.cc",
        "            overflow = false;",
        """            if (!recorder.gap()) return;
            overflow = false;""",
    )
    swap(
        "main.cc",
        "            if (!front.push(int16_t(chunk[i] >> 16)))",
        """            const int16_t sample = int16_t(chunk[i] >> 16);
            const bool ready = front.push(sample);
            if (ready != recorder.push(sample)) {
                ESP_LOGE(TAG, "capture clock mismatch");
                return;
            }
            if (!ready)""",
    )
    swap(
        "main.cc",
        """            if (result && !overflow)
                ESP_LOGI(TAG, "dog=%d home=%d voice=%d score=%.4f net_us=%u", score >= kUnified,
                         score >= kHome, score >= kVoice, score, us);""",
        """            if (overflow) break;  // The next read will discard this epoch.
            Evidence e{};
            if (!recorder.advance(result != 0, score, e)) {
                ESP_LOGE(TAG, "capture failed");
                return;
            }
            if (result)
                ESP_LOGI(TAG, "dog=%d present=%d confirmed=%d notify=%d score=%.5f net_us=%u",
                         e.candidate, e.present, e.confirmed, e.notify, score, us);""",
    )


if __name__ == "__main__":
    main()
