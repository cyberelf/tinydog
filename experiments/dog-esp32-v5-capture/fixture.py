"""Add one local raw input to a disposable verification build only."""

import shutil
import sys
from pathlib import Path


def stage(folder, src):
    if not (0 < src.stat().st_size <= 360000 and src.stat().st_size % 2 == 0):
        raise ValueError("invalid PCM length")
    m = folder / "main"
    if (m / "fixture.pcm").exists():
        raise FileExistsError("already set")
    shutil.copy2(src, m / "fixture.pcm")
    shutil.copy2(Path(__file__).with_name("fixture.hpp"), m / "fixture.hpp")
    with (m / "CMakeLists.txt").open("a") as f:
        f.write('\ntarget_add_binary_data(${COMPONENT_LIB} "fixture.pcm" BINARY)\n')
    p = m / "main.cc"
    s = p.read_text().replace(
        'extern "C" void app_main()',
        '#include "fixture.hpp"\nextern "C" void app_main()',
    )
    s = s.replace(
        "    ESP_ERROR_CHECK(i2s_channel_enable(rx));",
        "    play_fixture();\n    return;",
    )
    p.write_text(s)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
