# 复核和运行 V11

## 复算已发布的分数

在本目录执行 `python3 replay11.py`。需要 Python 3.11 或更新版本。它校验配置、源码、结果摘要和匿名判定表，按窗口和录音分别汇总。模型文件存在时也校验权重。重新计算音频特征需要另外准备权重和原始输入。

## 输入自己的录音

本机完整实验包的 V6、V8、V10、V11 目录并列。V6 需要 encoder 和 weights 中的基础编码器，V8 需要 eff 与 yamnet.h5。vocal11 另用 V10 的发声定位模型。fused11 另用 V6、V8、V9 完整推理权重。V11 需要 models 中的学习权重、results 中的配置及 assets 中的三个额外编码器。公开仓库只提供代码、配置和匿名判定。外部权重遵循各上游许可。

```sh
python -m pip install -r requirements.txt
python assets11.py --check
python infer11.py recording.wav
python infer11.py recording.wav --device mps --branch room11 vocal11 unified11
```

默认在 CPU 使用家庭分支。程序在本地将输入转成 16 kHz 单声道，每行输出起止秒数、距阈值的分数和判定。分数大于或等于零就输出 1。分数未经概率校准。模型利用整段上下文，需要离线运行。可用 `--scratch` 指定临时目录。

## 重建主要分支

先参考 [V6](../dog-teacher-v6/)、[V8](../dog-teacher-v8/REPRODUCE.md) 与 [V10](../dog-teacher-v10/REPRODUCE.md) 准备数据、权重、V6 的历史预测数组和 V10 的 local 评测记录。V6 还需要 results/extra_sources.json 和原分区表。先运行下方准备与训练步骤，再生成评测预测，最后计分。

V6、V8、V10、V11 和 RUN 均为绝对路径。V11 指向新的源码副本，仅复制本目录的 Python 文件、requirements.txt 和 assets.json。RUN 是独立的可写工作目录，含与 V10 同版的 Barkopedia 文件、real.tar.gz、fresh.tar.gz、meta.tar.gz 和 AudioSet Strong 三份 TSV。缓存以分区和模型名为键，改变输入或重训时应使用新目录。

```sh
cd "$RUN"
export PYTHONPATH="$V11:$V8:$V6:$V10"
export DEVICE=mps
python "$V11/weak.py"
python "$V11/assets11.py"
python "$V11/train11.py" features --device "$DEVICE" --v8 "$V8"
python "$V11/train11.py" train --device "$DEVICE" --v10 "$V10"
python "$V11/predict11.py" freeze
python "$V11/train11.py" heldout_audio --device "$DEVICE" --v8 "$V8"
python "$V11/baselines.py" fresh test --v8 "$V8"
python "$V11/predict11.py" predict --v10 "$V10" --device "$DEVICE"
python "$V11/grade11.py" --v6 "$V6" --v8 "$V8" --v10 "$V10"
python "$V11/errors11.py" --local "$V10/local"
python "$V11/replay11.py"
```

训练仅使用 room、extra、strong，开发使用 cal、valid 和弱标注 weak。预测模块先输出 fresh 和 test 两批的数组与校验值。grade11.py 逐项核对录音顺序、窗口起点、分组和旧版标签，再按原口径计分。V8 判定表中早期的来源标志由 V8 后续审计的 75 段合并清单补全。训练在 Apple Silicon、Python 3.11、PyTorch 2.8 上完成。不同运行设备、批次和训练随机性可能使分数有差异。

半秒分段网络、其他声学特征和数据审计工具保留供研究。重建正式分支无需运行全部探索脚本。外部动物数据下载器另需 pyarrow 18.1.0、thrift 0.22.0。该批数据未参与 V11 的训练。
