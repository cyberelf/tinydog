# ESP32 V2 复算和部署

## 从现有结果开始

在本目录运行 `python3 check.py`，或在项目根目录运行 `python3 tools/check.py`。前者仅需 Python 3.11 标准库，核对分组计数、全部精确率与召回率、诊断上界、版本差异、量化配置和固件记录。使用带 NumPy 的 Python 运行 `python3 tools/paired.py` 可重做配对重采样。公开目录不含录音、权重、可执行程序或私有路径。

使用本地实验包时，设 `B` 为 V2 实验包的绝对路径。第一条命令额外核对模型和固件摘要、固件内嵌的图、模拟器自检和本地可执行文件。第二条在 macOS arm64 上对单声道 16 kHz、16 位 PCM WAV 输出 CSV。通用版和精简版读 dog，专用版读同名列。录音不足一秒时末尾补零，超过一秒只处理完整窗口。

```sh
python3 check.py "$B"
python3 "$B/detect.py" --profile compact mono16.wav
```

## 固件

沿用 [V1 工程和接线说明](../dog-esp32-v1/REPRODUCE.md)。设 `V` 为本仓库 experiments/dog-esp32-v1 的绝对路径，`R` 为 experiments/dog-esp32-v2，`T` 为独立的临时目录。使用 ESP-IDF 5.4.1、esp-tflite-micro 1.4.4、esp-nn 1.6.0 和 Espressif Xtensa QEMU。切换版本时必须整对更换模型和参数头文件，后者同时定义缓存和两块张量区的大小。

```sh
export TMPDIR="$T" TEMP="$T" TMP="$T"
cp -R "$V/esp32" "$T/esp"
mkdir -p "$T/esp/model"
profile=compact
cp "$B/profiles/$profile/dog.tflite" "$B/profiles/$profile/params.hpp" "$T/esp/model/"
cd "$T/esp"
IDF_TARGET=esp32 idf.py build
python3 "$V/tools/boot.py" build
```

`SELFTEST OK` 和 `ready` 仅表示模拟器启动检查通过。刷写包中的 README 标有芯片、分区、接线和读数规则。刷写会覆盖引导程序、分区表和应用，应先确认目标和备份。未在实机验证能否连续按时处理音频。已核验的本地包可用 `python3 "$R/tools/firmware.py" "$B"` 重建四个 ZIP。

## 用私有训练材料重做

按 [V1 训练环境和目录约定](../dog-esp32-v1/REPRODUCE.md)准备 P、E、C、T、U 和 TF。另需 C 同级的 local98 目录中 strong、room、weak 三份 .npy，来自 [V98](../dog-teacher-v98/existing98.py)。U 为 MLX 训练环境，TF 为 TensorFlow 导出环境。以下命令在同一个新的临时目录执行。每次更换训练或预处理参数都应换目录，避免读到旧特征。

```sh
export P E C T TMPDIR="$T" TEMP="$T" TMP="$T" PYTHONPATH="$V/tools"
cd "$T"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I"$V/esp32/main" "$V/tools/features.cpp" -o mel.so
"$U" "$V/tools/prepare.py"
"$U" "$R/tools/stream_features.py"
"$U" "$R/tools/off.py"
"$U" "$R/tools/narrow.py"
"$U" "$R/tools/teacher.py"
"$U" "$R/tools/train.py"
"$TF" "$R/tools/quant.py" jointmap9 narrowLocal localVoice homeMap9
```

`train.py` 默认重训四个选定配置，也可以传入 [development.json](results/development.json) 中的名称，或用 `--all` 重训全部 52 组。对需要的候选执行 `quant.py` 后可用 `"$U" "$R/tools/inventory.py"` 输出本次开发记录。按配置复训只读取训练参数，权重和门槛由本次开发数据决定。即使固定随机种子，MLX 重训也可能有波动。

要准确还原已评测版本，可在运行 prepare.py 后跳过特征缓存、教师和训练步骤，将 B/models 下四组 .npz 和同名 .json 复制到 T，再执行上面的 quant.py。它仅用训练音频做量化代表集，并在 valid 与 cal 上校准门槛。

### 先冻结，后复测

需要 `$T/esp/managed_components` 中的 Micro 源码。没有构建过时先复制前述工程，放入一份导出的 TFLite 图并在工程里运行 `IDF_TARGET=esp32 idf.py reconfigure` 下载依赖。随后执行以下命令。

```sh
cd "$T"
"$U" "$V/tools/microbuild.py"
"$U" "$R/tools/release.py" lock
"$U" "$V/tools/parity.py"
"$U" "$V/tools/prepare.py" anonymous72
"$U" "$V/tools/restore.py"
"$TF" "$V/tools/infer90.py" jointmap9,narrowLocal test fresh anonymous72
"$TF" "$V/tools/infer90.py" localVoice test
"$TF" "$V/tools/infer90.py" homeMap9 fresh anonymous72
"$U" "$R/tools/release.py" grade
"$U" "$V/tools/errors.py"
```

锁定步骤拒绝已有历史推理结果的目录。复测需要 V1 说明中的 test_audios、fresh.tar.gz 和历史顺序及标签清单。结果在 T 下的 report.json、groups.csv、errors.json 和 parity.json。对照 [frozen.json](results/frozen.json) 时，先确保比较的是同一份权重和同一套校准数据。

再次验证原始 PCM 路径时，传入与本次评分模型匹配的本地包，运行 `"$U" "$R/tools/pcm_check.py" "$B"`。每个本地程序由 `"$U" "$V/tools/microbuild.py" "$B/profiles/$profile"` 生成，产物是 T 下的 `$profile-pcm`，放入对应版本目录并命名为 tinydog-macos-arm64。若 A 为 V1 本地包，可用 `"$TF" "$R/tools/cost.py" "$A" "$B"` 复算两版的跨窗缓存和每次卷积乘加数。
