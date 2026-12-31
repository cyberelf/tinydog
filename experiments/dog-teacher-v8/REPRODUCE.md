# 复算与重训

## 从公开仓库直接复算

在本目录执行 `python3 replay.py`。只需 Python 3.11 标准库。仓库保留了两张去掉文件名的逐窗口表，每行包含本地录音序号、分组、半秒序号、原始二值标签及各模型二值判定。脚本会重算 997 段家庭、去掉 57 段旧清单、去掉 75 段合并清单以及 345 段 Barkopedia 的混淆矩阵与分数，并与已保存报告比对。安装 NumPy 后可用 `python3 intervals.py` 重做配对重采样。这些操作核对打分，不重新执行神经网络。

## 本地完整包

用于新录音的 [infer.py](infer.py) 要求同级有完整 V6 实验包，并且本目录有本轮权重。GitHub 不分发 V6 编码器、各轮训练权重、第三方检查点或试听音频。具备完整依赖后可用下列命令。流程只读取本地输入，不向远程服务发送音频。

```sh
python -m pip install -r requirements.txt
python infer.py --device cpu --mode joint9 recording.wav
python infer.py --device mps --mode precision9 recording.wav
python infer.py --mode vocal8 dog.wav
```

用 --v6 和 --models 指定其他位置。多声道按均值合并后转为 16 kHz。每 0.5 秒输出一秒窗口，margin 达到 0 时为阳性，分值未校准成概率。模型使用未来上下文，不是流式告警器。长录音按 10 秒分块，跨块邻域仍限制在同一录音。一次可用多个文件路径。6 段录音的 99 个窗口已在 [CPU](results/cpu_replay.json) 和 [MPS](results/mps_replay.json) 按 6 个模式复查，二值判定均一致，浮点分数存在细小差别。

## 研究重训

下面记录本轮命令。需要完整 V6 的 valid、cal、test、fresh 证据、oof、已锁定分数、评测真值、模型和编码器，见 [V6](../dog-teacher-v6/) 的说明。在隔离的可写实验副本中进行，生成的结果会更新副本里的选择记录和报告。外部资源遵守原提供方的使用条件，请先检查可用性和所需存储。资源清单中的哈希用于确认原版本。

```sh
export PYTHONPATH="$V6"
export DEVICE=mps
cd "$RUN"
python "$V6/fetch.py"
python "$V6/newdata.py" real fresh meta
python "$V8/resources.py"
python "$V8/extract.py" --device "$DEVICE" valid cal fresh test room strong
python "$V8/build.py" fit valid cal test fresh
python "$V8/fit.py"
python "$V8/compare_labels.py"
python "$V8/truth8.py"
python "$V8/frames8.py" --device "$DEVICE" valid cal fresh test room strong
python "$V8/multidata.py" --device "$DEVICE" mn10 valid cal fresh test room strong
python "$V8/multidata.py" --device "$DEVICE" --batch 6 mn40 valid cal fresh test room strong
python "$V8/refine8.py"
python "$V8/precision9.py"
python "$V8/evaluate7.py" --v9
python "$V8/review8.py"
python "$V8/replay.py" --write
python "$V8/intervals.py"
python "$V8/limits.py"
python "$V8/player.py" "$RUN/listen.html"
```

V6、V8 和 RUN 均使用绝对路径，分别指向上一轮完整目录、本轮源程序副本、空的可写数据目录。训练权重和 choice 文件写在 RUN，评测表写至 V8/results。保持该次重训的配置文件与权重成套使用。不同硬件、批次、软件版本和模型文件时间戳可能影响分数、序列化哈希和最终决策。播放器只面向本机，嵌入选定的原音，不能提交到仓库。

## 资源和类别

- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) 提供 521 类输出，使用原始 HDF5 参数。前端按 16 kHz、25 ms 帧、10 ms 帧移、64 个梅尔频带实现。
- [EfficientAT](https://github.com/fschmid56/EfficientAT) 使用 v0.0.1 发布的 mn10_as 和 mn40_as。mobile.py 从参数构造推理图，以局部、中程、整段三种池化方式使用分类头。其 527 类索引与 YAMNet 分开处理。
- [AudioSet Strong](https://research.google.com/audioset/download_strong.html) 原始 TSV 用于分区校验、补足训练与开发监督和事后审计。truth8.py 禁止用评测分区构建训练目标。review8.py 在预测完成后才对比另一份标注。
- [DCASE Task 4](https://dcase.community/challenge2022/task-sound-event-detection-in-domestic-environments) 与 [Barkopedia](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection) 沿用历史文件清单和哈希。没有新增家庭评测文件。
