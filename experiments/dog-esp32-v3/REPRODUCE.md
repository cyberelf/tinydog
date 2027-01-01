# ESP32 V3 复算与构建

## 验证已有结果

在本目录运行 `python3 check.py`，只需 Python 3.11 标准库。它从分组数据重算混淆矩阵和指标，检查八个候选的选取、模型字节数、启动记录、抽样一致性和相对 V2 精简版的分差。使用带 NumPy 的 Python 运行 `PYTHONPATH=../dog-esp32-v2/tools python3 tools/compare3.py`，可重做 10,000 次配对重采样。

有本地实验包时，将其绝对路径赋给 `B`。默认读取开发集选出的主模型。指定 `--profile` 可切换 k32、k64、k128、k256。输入为单声道、16 kHz、16 位 PCM WAV，读 CSV 的 `dog` 列。每个文件单独启动，短于 1 秒的录音补零，之后只算完整窗口。

```sh
python3 check.py "$B"
python3 "$B/detect.py" mono16.wav
python3 "$B/detect.py" --profile k64 mono16.wav
```

## 重新训练

私有录音、教师目标、权重与设备固件均未纳入公开源码。按 [V1 环境约定](../dog-esp32-v1/REPRODUCE.md) 设置项目根目录 P、实验目录 E、训练缓存 C、独立临时目录 T、训练 Python 路径 U 和导出 Python 路径 TF。训练环境为 Apple Silicon、Python 3.11、MLX 0.30.5、NumPy 1.26.4、SciPy 1.17.1、h5py 3.13.0、SoundFile 0.13.1，独立导出环境为 TensorFlow 2.18.1、NumPy 1.26.4、h5py 3.16.0。使用 [V2 训练材料](../dog-esp32-v2/REPRODUCE.md)中的 local98 和 V14 弱标注分数。V3 不读取 yamnet.h5。历史复测需要 V1 的音频及分组文件，包含在 T 下按原始摘要核对的 fresh.tar.gz 和 test_audios。

```sh
export P E C T TMPDIR="$T" TEMP="$T" TMP="$T"
export V="$E/dog-esp32-v1" W="$E/dog-esp32-v2" R="$E/dog-esp32-v3"
export PYTHONPATH="$R/tools:$V/tools:$W/tools"
cd "$T"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I"$V/esp32/main" "$V/tools/features.cpp" -o mel.so
"$U" "$R/tools/prepare3.py"
"$U" "$R/tools/train3.py" 32 64 128 256
"$TF" "$R/tools/export3.py" stream32 stream64 stream128 stream256
"$U" "$R/tools/train3.py" 32 64 128 256 --tag deep --epochs 27 --steps 140
"$TF" "$R/tools/export3.py" deep32 deep64 deep128 deep256
```

浮点训练设定了随机种子，重新训练的权重与最佳轮次仍可能变化。请用全新的 T，避免复用旧的预测缓存。若只需核查已报告的得分，可使用锁定摘要和匿名分组表。

## 先锁定，再回放

在已激活 ESP-IDF 5.4.1、安装 Xtensa QEMU 的终端下操作。工程沿用 [V1](../dog-esp32-v1/esp32/)，使用 esp-tflite-micro 1.4.4 和 esp-nn 1.6.0。以下第一次复制仅供组件配置，构建时逐个换入已冻结的模型和配套参数。

```sh
cd "$T"
cp -R "$V/esp32" esp
mkdir -p esp/model
cp stream32.tflite esp/model/dog.tflite
export IDF_TARGET=esp32
(cd esp && idf.py reconfigure)
"$U" "$V/tools/microbuild.py"
"$U" "$R/tools/release3.py" freeze
"$U" "$V/tools/parity.py"
"$U" "$V/tools/prepare.py" anonymous72
"$U" "$V/tools/restore.py"
names=$("$U" -c 'import json;print(",".join(json.load(open("development.json"))["models"].values()))')
"$TF" "$V/tools/infer90.py" "$names" test fresh anonymous72
"$U" "$R/tools/release3.py" grade
"$U" "$V/tools/errors.py"
python "$R/tools/build3.py"
"$U" "$R/tools/bundle3.py" "$B"
```

最后两步分别使用 ESP-IDF 的 Python 和训练 Python，B 应指向一个尚未创建的私有目录。每个固件会在 ESP32 模拟器启动，包内另含 macOS arm64 的 PCM 回放程序。若要复算新训练的结果，将 B 下的 results 放入独立的实验副本，再对该副本运行 `check.py "$B"`。接线、分区和刷写前的备份要求见 [固件说明](../dog-esp32-v1/REPRODUCE.md)。未验证实机时延、功耗或连续录音稳定性。
