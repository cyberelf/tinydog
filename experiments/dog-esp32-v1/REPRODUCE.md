# ESP32 V1 复算、构建与上板

## 只检查公开实验记录

从本目录运行 `python3 check.py`。需要 Python 3.11 或更新版本，仅用标准库。脚本按匿名来源组重新加总逐窗命中、误报、漏报和正确拒绝，核对两套门槛、报警计数、量化对照和资源记录。它不能从汇总表还原原始音频或重新推理。项目根目录的 `python3 tools/check.py` 也包含这项检查。

公开仓库只存源码和去标识结果，不包含录音、模型参数或可执行程序。下文的 `A` 是本地实验包的绝对路径，`R` 是本目录的绝对路径。所有构建放在独立的临时目录 `T` 下。

## 有本地实验包时

```sh
python3 "$R/check.py" "$A"
python3 "$A/detect.py" mono16.wav --profile compact
```

本地包自带 macOS arm64 程序。音频应为单声道、16 kHz、16 位 PCM WAV。每次启动都清空历史。输入不足一秒时补零至一秒，超过一秒后仅计算完整窗口。输出 CSV 的时间单位为秒。通用版或精简版取 `dog`，家庭专用版取 `home`，犬声专用版取 `voice`。同一个模型的三列只改变门槛。

### 构建一版固件

先激活 ESP-IDF 5.4.1。锁定的依赖是 esp-tflite-micro 1.4.4 和 esp-nn 1.6.0。请使用空的临时构建目录。每次改版本，务必一起更换 `dog.tflite` 和 `params.hpp`。

```sh
cp -R "$R/esp32" "$T/esp"
mkdir "$T/esp/model"
profile=compact
cp "$A/profiles/$profile/dog.tflite" "$A/profiles/$profile/params.hpp" "$T/esp/model/"
cd "$T/esp"
IDF_TARGET=esp32 idf.py build
python3 "$R/tools/boot.py" build
```

最后一步使用 Espressif 的 `qemu-system-xtensa`，也可用环境变量 `QEMU` 指定路径。脚本在构建目录生成一份模拟 Flash 镜像。成功时需要同时出现 `SELFTEST OK` 和 `ready`。编译时刻等信息会影响固件摘要，已分发的固件按 [resources.json](results/resources.json) 核验。

### 使用现有固件

目标是经典 ESP32，DIO 40 MHz，使用 2 MB Flash 布局。单应用分区，无 OTA。I²S 飞利浦格式，单声道左槽，每个 32 位样本取高 16 位。BCLK 接 GPIO26，WS 接 GPIO25，DIN 接 GPIO33。其他芯片、引脚或麦克风格式需相应修改和重编。

刷写会覆盖引导程序、分区表和应用。操作前核对芯片和分区并备份原设备。解压所选固件后进入含 `flash_args` 的目录，将 `PORT` 指向目标串口。在 ESP-IDF 5.4.1 的 Python 环境中执行下列命令。

```sh
python -m esptool --chip esp32 --port "$PORT" write_flash @flash_args
python -m serial.tools.miniterm "$PORT" 115200
```

先确认启动自检通过。采集后观察 `net_us` 与 `audio gap`。前者只统计调用模型和分类器的微秒数，不包括 FFT、排队和采音。收到队列溢出或丢块通知时，固件清空历史并重新收满 1 秒。没有实测证明连续运行时能守住每 500 ms 一次的节奏。

## 从私有训练材料重建

本轮在 Apple Silicon 上训练，使用 Python 3.11、NumPy 1.26.4、MLX 0.30.5、h5py 3.13.0、SciPy 1.17.1、SoundFile 0.13.1。独立的导出环境使用 TensorFlow 2.18.1、NumPy 1.26.4、h5py 3.16.0。将训练环境和导出环境的 Python 可执行文件分别设为 `U`、`TF`。设置下列变量，路径均为绝对路径。

|变量|内容|
|---|---|
|P、E、R|项目根目录、其下的 experiments、当前实验目录|
|C|已归档的 cache10，含 PCM、manifest、supervision、弱标注的三组 V14 教师分数。上一级需有 local72/events.json|
|T|新的临时工作目录，设置 TMPDIR、TMP、TEMP 指向它。历史复测还需在此放入 fresh.tar.gz 和 test_audios|
|P 的同级目录|dog-teacher-v8/yamnet.h5、dog-teacher-v6/results 的哈希清单、dog-cascade-v1/results 的历史顺序和标签、dog-teacher-v10/local 的事件标注|

使用 [V8 锁定的 YAMNet 权重](../dog-teacher-v8/resources.py)。[前五层到半秒的切分](tools/splitfeat.py)和板上计算方式一致。以下命令在同一个临时目录中执行。没有现有固件时，先复制 esp32 到 `$T/esp` 并在其下创建 `model` 目录，在导出第一份模型后放入一份 `dog.tflite`，再在 `esp` 目录执行 `IDF_TARGET=esp32 idf.py reconfigure` 获取依赖。若已按上节编译过固件，可以复用该目录。

```sh
export P E R C T TMPDIR="$T" TEMP="$T" TMP="$T"
cd "$T"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I"$R/esp32/main" "$R/tools/features.cpp" -o mel.so
"$U" "$R/tools/prepare.py"
"$U" "$R/tools/splitfeat.py"
"$U" "$R/tools/augment.py"
"$U" "$R/tools/context.py"
for name in ctx10p10f0wra ctx7p8f0wra ctx10p10f0dogr ctx10p10f0whomer
do
    "$TF" "$R/tools/export90.py" "$name"
    "$TF" "$R/tools/infer90.py" "$name" valid cal
    "$U" "$R/tools/score90.py" "$name"
done
# Prepare esp/managed_components here if absent.
"$U" "$R/tools/microbuild.py"
"$U" "$R/tools/freeze90.py"
"$U" "$R/tools/parity.py"
```

`freeze90.py` 生成四个以训练名称命名的目录和冻结清单。文件名与部署名的对应关系见 [frozen.json](results/frozen.json)。将同目录的图和头文件一起放入固件工程。给 `microbuild.py` 额外传入包含该头文件的目录可生成桌面 PCM 程序，文件名为目录名后加 `-pcm`。

### 历史复测

```sh
cd "$T"
"$U" "$R/tools/prepare.py" anonymous72
"$U" "$R/tools/restore.py"
"$TF" "$R/tools/infer90.py" ctx10p10f0wra,ctx7p8f0wra fresh test anonymous72
"$TF" "$R/tools/infer90.py" ctx10p10f0dogr test
"$TF" "$R/tools/infer90.py" ctx10p10f0whomer fresh anonymous72
"$U" "$R/tools/grade90.py"
"$U" "$R/tools/errors.py"
```

输出 `report.json`、`groups.csv` 和 `errors.json`。评分时核对历史波形哈希、时间标签、分数和已冻结门槛，不根据复测选择新参数。若更换数据、模型或处理代码，请在新目录重跑，避免复用旧特征。复测后的附加试验可运行 `tools/challenge.py`，只对新产生的三个模型执行导出、开发集推理和校准，记录在 [development.json](results/development.json) 中。
