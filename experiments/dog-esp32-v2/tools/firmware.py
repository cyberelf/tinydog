"""Package QEMU-tested ESP32 images, their digests and per-profile instructions."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def assemble(root, version="V2"):
    resources = json.loads((root / "results/resources.json").read_text())
    for key, info in resources.items():
        field = key if key in ("voice", "home") else "dog"
        src = root / "profiles" / key / "firmware"
        files = {name: (src / name).read_bytes() for name in info["sha256"]}
        assert all(
            hashlib.sha256(data).hexdigest() == info["sha256"][name]
            for name, data in files.items()
        )
        files["README.md"] = f"""# TinyDog ESP32 {version} · {key}

本包已经过 Xtensa QEMU 启动自检，尚未做实机录音、时延或功耗测试。适用经典 ESP32，Flash 布局 2 MB，DIO 40 MHz，无 OTA。使用 I²S 飞利浦格式单声道左槽，取 32 位样本的高 16 位。BCLK 接 GPIO26，WS 接 GPIO25，DIN 接 GPIO33。

刷写会覆盖引导程序、分区表和应用。请确认芯片和分区并备份原设备。解压后进入含 flash_args 的目录，在 ESP-IDF 5.4.1 的 Python 环境里将 PORT 设为实际串口。确认 SHA256SUMS 后执行以下命令。

```sh
shasum -a 256 -c SHA256SUMS
python -m esptool --chip esp32 --port "$PORT" write_flash @flash_args
python -m serial.tools.miniterm "$PORT" 115200
```

启动看到 SELFTEST OK 和 ready 后，读取 {field} 列，1 代表检出犬声。首窗需要 1 秒，以后每半秒更新。net_us 只统计推理，实际效果还需检查 slow inference、audio gap、麦克风增益和连续采集稳定性。
""".encode()
        files["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in files.items()
        ).encode()
        archive = root / (key + ".zip")
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        with ZipFile(archive) as z:
            assert z.testzip() is None
            assert all(z.read(name) == data for name, data in files.items())
        print(key, archive.stat().st_size)


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
