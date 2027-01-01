# ESP32 V4 复算与部署

## 已有记录

在本目录运行 `python3 check.py`。它只依赖 Python 3.11 标准库，从匿名分组数据核对计数、指标、选择结果、训练材料摘要、资源、两轮复训和配对差值。使用带 NumPy 的 Python 运行 `PYTHONPATH=../dog-esp32-v2/tools python3 tools/compare4.py` 可重新计算 10,000 次配对重采样。按来源分组配对，同一轮中两个模型抽到相同的录音来源。

若 F 为本地 V4 实验包的绝对路径，可核对固件、模型和权重摘要。输入为单声道、16 kHz、16 位 PCM WAV，macOS arm64 回放程序输出 CSV。每条录音重新初始化，首窗 1 秒，每半秒更新。主模型为 `joint`，通用门槛判决为 `dog`。

```sh
python3 check.py "$F"
python3 "$F/detect.py" mono16.wav
python3 "$F/detect.py" --profile soft mono16.wav
```

## 重新训练

本仓库没有收录音频、缓存、权重或固件。使用 [V3 的训练环境和原始材料](../dog-esp32-v3/REPRODUCE.md)，另需 V2 精简版与 V3 k64 已锁定的浮点权重。设项目根目录为 P，E 为 P 下的 experiments。两个模型包分别放在 P 的同级目录 dog-esp32-v2、dog-esp32-v3。V2 教师在训练时需要 [V1 环境](../dog-esp32-v1/REPRODUCE.md)中的 dog-teacher-v8/yamnet.h5。每次训练用新的独立临时目录 T。按上述约定设置训练解释器 U、导出解释器 TF 和训练缓存 C。F 为尚未创建的私有实验包目录。

```sh
export P E C T U TF F TMPDIR="$T" TEMP="$T" TMP="$T"
export V="$E/dog-esp32-v1" W="$E/dog-esp32-v2"
export D="$E/dog-esp32-v3" R="$E/dog-esp32-v4"
export PYTHONPATH="$R/tools:$D/tools:$V/tools:$W/tools"
cd "$T"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I"$V/esp32/main" "$V/tools/features.cpp" -o mel.so
"$U" "$D/tools/prepare3.py"
"$U" "$R/tools/targets4.py"
"$U" "$R/tools/overlay4.py"
"$U" "$R/tools/train4.py" control mined
"$U" "$R/tools/train4.py" transfer both roomonly soft joint
"$U" "$R/tools/train4.py" overlay
"$TF" "$D/tools/export3.py" control mined transfer both roomonly soft joint overlay
```

`targets4.py` 只读训练分区。它先用 V3 k64 给负样本排序，再复原 V2 精简版浮点骨干和分类头，为学生生成每个位置的特征、整窗及六个区域的分数。`overlay4.py` 单独生成对齐的加噪输入。MLX 训练即使种子相同也可能有差异，交付版本以冻结文件记录的摘要为准。

## 锁定、回放和构建

沿用 V3 的 ESP-IDF 5.4.1、esp-tflite-micro 1.4.4、esp-nn 1.6.0 和 Xtensa QEMU。在已激活 ESP-IDF 环境的终端执行，保留上面所有环境变量。历史复测需要 T 下的 test_audios、fresh.tar.gz 和 V1 的私有分组记录。第一次复制模型供工程配置，构建会换入锁定的模型和匹配的分类头。

```sh
cd "$T"
cp -R "$V/esp32" esp
mkdir -p esp/model
cp control.tflite esp/model/dog.tflite
export IDF_TARGET=esp32
(cd esp && idf.py reconfigure)
"$U" "$V/tools/microbuild.py"
"$U" "$R/tools/release4.py" freeze
"$U" "$V/tools/parity.py"
"$U" "$V/tools/prepare.py" anonymous72
"$U" "$V/tools/restore.py"
"$TF" "$V/tools/infer90.py" control,mined,roomonly,transfer,both,soft,joint,overlay test fresh anonymous72
"$U" "$R/tools/release4.py" grade
"$U" "$V/tools/errors.py"
python "$D/tools/build3.py"
"$U" "$R/tools/repeat4.py"
"$U" "$R/tools/bundle4.py" "$F"
```

复训在 T 内的两个独立目录运行，只连接训练和开发材料。模型锁定后，复训结果不会用于更新选型或门槛。将 F 中的 results 放入单独实验副本再用对应的 `check.py "$F"` 检查新训练结果。接线和分区见各 ZIP 内的说明。没有执行实机刷写，实机运算时间、功耗、连续采音能力仍需实测。
