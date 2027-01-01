# V5 复算与部署

## 用公开结果检查

在仓库根目录执行下列命令。第一条只需 Python 3.11 标准库，检查开发排名、原始分组计数、两组均值、旧版对照和固件记录。第二条使用 NumPy 1.26.4，按相同随机种子复算配对区间。

```sh
python3 experiments/dog-esp32-v5/check.py
PYTHONPATH="$PWD/tools" python3 experiments/dog-esp32-v5/tools/paired5.py
```

公开表中的来源组为匿名编号。权重、录音、逐窗分数和可执行程序留在本地。若有本地 V5 包，令 `B` 指向该目录。先执行 `python3 experiments/dog-esp32-v5/check.py "$B"` 校验模型和构建摘要。macOS arm64 上可用 `python3 "$B/detect.py" mono16.wav --profile home` 测试单声道 16 kHz 16 位 PCM WAV。可选 accuracy、compact、tiny、home 或 voice。门槛已写入各模型，读取 dog 列即可。

## 从训练材料重做

先按 [V1 的环境约定](../dog-esp32-v1/REPRODUCE.md)准备目录和原始材料。`P` 为仓库根，`C` 为已归档的 cache10，`T` 为本次独立空目录，`U` 为训练 Python 3.11 的绝对路径。仓库同级需有 V1、V2、V4 三份私有端侧归档、V8 YAMNet 权重和 V1 所用历史清单。V2 配置使用其 models 子目录。重采样沿用仓库 tools/score_ba.py 的历史 BA 门槛。

本次使用 Apple Silicon、MLX 0.30.5、NumPy 1.26.4、h5py 3.13.0、ai-edge-litert 2.5.1、FlatBuffers 26.12.11、SciPy 1.17.1 和 SoundFile 0.13.1。模型导出直接更新锁定图的量化参数，不需要重新运行 TensorFlow 转换器。

```sh
export P C T U E="$P/experiments" TMPDIR="$T" TMP="$T" TEMP="$T"
export V="$E/dog-esp32-v1" F="$E/dog-esp32-v5"
export PYTHONPATH="$P/tools:$V/tools:$E/dog-esp32-v2/tools:$F/tools:$E/dog-esp32-v3/tools"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1
cd "$T"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I"$V/esp32/main" "$V/tools/features.cpp" -o mel.so
"$U" "$F/tools/fit5.py"
```

[训练入口](tools/fit5.py)按 [候选清单](tools/summary5.py)提取特征、训练并初筛。使用每个模型的最佳开发轮次。加深到第 11 层的对照使用同一套 V8 权重。初筛采用优化算子缓存并估算投影量化，分数仅用于选型。可选的场景分数实验由 `mix5.py trunk_near` 运行，不参与部署。

## 固定模型和门槛

另开已激活 ESP-IDF 5.4.1 的终端，保留上述目录变量，避免向 IDF 的 Python 环境混入训练依赖。按 V1 工程使用 esp-tflite-micro 1.4.4、esp-nn 1.6.0、Xtensa QEMU。初次配置需有占位模型以便取得锁定的组件。

```sh
cd "$T"
cp -R "$V/esp32" esp
mkdir -p esp/model
cp "$P/../dog-esp32-v1/profiles/accuracy/"{params.hpp,dog.tflite} esp/model/
(cd esp && IDF_TARGET=esp32 idf.py reconfigure)
```

回到训练终端。最终推理使用 LiteRT BUILTIN_REF。每个工作线程从自身第一个窗口的前半秒预热，跨录音清空状态。只有半秒声学缓存跨窗，分类器的历史在按顺序合并特征后计算。开发集每个不同分数的切分点都参与 BA 比较。先完成冻结，之后才运行历史推理。

```sh
cd "$T"
"$U" "$V/tools/microbuild.py"
"$U" "$F/tools/release5.py" freeze
"$U" "$V/tools/parity.py"
```

确认 parity.json 的 mismatches、max_lsb 全部为零。在已激活 IDF 的终端执行 `bash "$F/tools/firmware5.sh"`，逐个编译和启动模拟器。脚本只写临时目录，不连接开发板。若需单独编译一款，必须同时换入该款的 dog.tflite 和 params.hpp。

## 复测与打包

按 V1 的数据清单将 test_audios 和 fresh.tar.gz 放在临时目录。回到训练终端。以下最后两条命令要求 `B` 是本次新包的尚不存在的输出目录。

```sh
cd "$T"
"$U" "$V/tools/restore.py"
"$U" "$V/tools/prepare.py" anonymous72
"$U" "$F/tools/release5.py" replay
"$U" "$V/tools/errors.py"
"$U" "$F/tools/bundle5.py" "$B"
"$U" "$F/check.py" "$B"
```

最后一条用于验证与现有归档完全一致的本地包。不同硬件、训练框架或编译器可能改变权重和文件摘要。若是新实验，请保留新包自己的 results 和校验记录，勿替换此前的对照组。
