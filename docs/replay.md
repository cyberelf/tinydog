# 运行与复核

## ESP32 V5 检测、连叫确认与整阵录音

在仓库根目录执行以下命令，只需 Python 3.11 标准库和本仓库的公开结果。三项也已纳入 `python3 tools/check.py`。

```sh
python3 experiments/dog-esp32-v5/check.py
python3 experiments/dog-esp32-v5-post/check.py
python3 experiments/dog-esp32-v5-capture/check.py
```

分别检查模型选择和逐窗计数、不同确认规则的 BA 与配对差值、录音统计与设备记录。要用分数或原始波形重放，需要另备私有输入。[模型复算与部署](../experiments/dog-esp32-v5/REPRODUCE.md) · [确认规则回放](../experiments/dog-esp32-v5-post/) · [录音和串口测试](../experiments/dog-esp32-v5-capture/)

## V13 开发集

执行 `python3 experiments/dog-teacher-v13/replay13.py`，从三份匿名折外决策重算两套开发集的逐窗分数和额外一套录音级结果。详见 [V13 说明](../experiments/dog-teacher-v13/REPRODUCE.md)。

## V12 逐窗与录音指标

执行 `python3 experiments/dog-teacher-v12/replay12.py` 比较与 V11 共享的每一行判定，重算原始分数及去掉已知训练来源重合后的分数。见 [V12 依赖和训练步骤](../experiments/dog-teacher-v12/REPRODUCE.md)。

## 逐窗与整段声源

执行 `python3 experiments/dog-teacher-v11/replay11.py` 校验锁定清单并从逐窗判定重新计算 V11 和旧版的结果。输入新音频需要另行准备权重，详见 [V11 运行说明](../experiments/dog-teacher-v11/REPRODUCE.md)。

## 完整发声片段

执行 `python3 experiments/dog-teacher-v10/replay.py` 核对 V10 逐录音统计和源码哈希。仓库自检也包含这一步。重新从音频定位发声起止点需要完整模型，见 [V10 运行说明](../experiments/dog-teacher-v10/REPRODUCE.md)。

## 没有录音和外部权重时

在仓库根目录运行 `python3 tools/check.py`。它用 Python 3.11 标准库编译检查源码、解析 JSON、核对 V6 锁定的 9 份程序和选择文件、从两轮 TP、FP、FN、TN 复算指标。检查还会实际编译四档 H2 并运行固定输入的分数测试。需要一个 C11 编译器，通过环境变量 CC 可指定它。测试采用本机 CPU，无法验证 ESP32 整机的时延和能耗。

## 跑一条自己的录音

```sh
ffmpeg -i recording.wav -ac 1 -ar 16000 -c:a pcm_s16le mono16.wav
python3 tools/detect.py mono16.wav --size micro
python3 tools/detect.py mono16.wav --size eight --home
```

输入至少 1 秒。已有合适的 PCM WAV 可以省略转换。每个文件独立初始化。每 20 ms 输入 320 个采样点，满一秒首次判定，之后每半秒一次。输出为 CSV。score 是整数分数，达到 threshold 时 dog 为 1。尾部未满半秒不补零。可选 tiny、micro、four、eight。默认采用各档原始阈值，--home 使用已冻结的家庭阈值。分数不能跨档比较，家庭误报很高，建议先回放再考虑告警。板上接入参见 [C 接口和内存](../experiments/dog-heuristic-v2/esp32/)。

## 重训与研究归档的边界

- 每个实验目录自成一套，路径和模块可能同名。单独建环境，按目录中的依赖和说明运行。需要临时目录时先在外部设置 TMPDIR 和 DOG_SCRATCH，选择足够大的可写位置。
- 公开快照保留训练、搜索、推理、评测源码和当时的结果摘要。历史 README 描述原作者的完整实验包。未上传原音频、第三方预训练文件、神经网络或树模型权重、板端固件二进制、早期人工盲测提交包及部分逐窗缓存。归档时间按整理时记录。
- 源清单使用公开数据的文件名、分组及校验和。音频和模型需要依各自提供方的授权、可用性和版本获取。公开仓库本身无法一键重建历史完整包。某些旧版启动器从相邻目录复制已冻结权重，缺少这些输入时不要直接执行。V6 还需上一轮编码器、参考模型、本轮模型和原分区文件，详见 [V6 方法](../experiments/dog-teacher-v6/METHOD.md) 和 [重训步骤](../experiments/dog-teacher-v6/reproduce.sh)。
- 可从 [来源与哈希](../experiments/dog-teacher-v6/results/sources.csv)、[家庭录音分区](../experiments/dog-teacher-v6/results/partitions.csv) 和 [已知重叠](../experiments/dog-teacher-v6/results/known_overlap.json) 核对数据。保留项目内第三方许可说明。公开访问不改变任何第三方许可。

## V14 和 V15 的开发结果

`python3 experiments/dog-teacher-v14/replay14.py` 检查查重记录、分组和三个分区的匿名折外结果。`python3 experiments/dog-teacher-v15/replay15.py` 对照同一批犬声录音，逐窗核对两个方案的差异。详见 [V14 重训步骤](../experiments/dog-teacher-v14/REPRODUCE.md) 和 [V15 重训步骤](../experiments/dog-teacher-v15/REPRODUCE.md)。

## V16 至 V18 的开发结果

在仓库根目录运行下列命令，按 [V14 的匿名逐窗判断](../experiments/dog-teacher-v14/results/)和每版的差异清单复算。脚本只依赖 Python 3.11 标准库，不需要权重、网络连接或原始录音。

```sh
for v in 16 17 18
do
    python3 experiments/dog-teacher-v16/paired16.py "experiments/dog-teacher-v$v"
done
```

重新提取声学特征和训练模型请按各版本说明准备数据与依赖。[V16 音频模型](../experiments/dog-teacher-v16/) · [V17 联合训练](../experiments/dog-teacher-v17/) · [V18 重复声音与边界](../experiments/dog-teacher-v18/)

## V19 至 V21 的逐窗对照

在仓库根目录运行以下命令，按 V14 的匿名标签与决策，逐项复算误报和漏报。只需要 Python 3.11 标准库。三个版本目录还包含按录音关联组或频道重抽样的区间报告。生成区间时要重新读取本地数据中的分组，源标识不会写入公开结果。

```sh
for v in 19 20 21
do
    python3 experiments/dog-teacher-v16/paired16.py "experiments/dog-teacher-v$v"
done
```

训练与对照说明见 [V19 玩耍录音](../experiments/dog-teacher-v19/)、[V20 录音相似度](../experiments/dog-teacher-v20/)和 [V21 半秒合并](../experiments/dog-teacher-v21/)。

## V22 至 V25 的逐窗复核

在仓库根目录执行以下命令，复算同一折上的计数。V23 第二个脚本分别汇总每只狗和每一折的计数，核对能否还原相同的总数。

```sh
for v in 22 23 24 25
do
    python3 experiments/dog-teacher-v16/paired16.py "experiments/dog-teacher-v$v"
done
python3 experiments/dog-teacher-v23/replay23.py
```

训练依赖和完整运行顺序见 [V22](../experiments/dog-teacher-v22/)、[V23](../experiments/dog-teacher-v23/)、[V24](../experiments/dog-teacher-v24/)和 [V25](../experiments/dog-teacher-v25/)。匿名判定复核只需标准库。重新训练需另行获取相应数据及模型。

## V26 家庭录音的折外判定

运行 `python3 experiments/dog-teacher-v16/paired16.py experiments/dog-teacher-v26`，分别复算单模型和组合结果。[训练步骤](../experiments/dog-teacher-v26/)说明如何检查未知时间的整段标签和补齐位置。

## V27 至 V28 分离声源和复听共错窗口

两个版本都支持在各自目录运行 `python3 ../dog-teacher-v16/paired16.py .`。另在 [V28](../experiments/dog-teacher-v28/) 执行 `python3 replay28.py`，复核不同组共同出错的次数。[V27](../experiments/dog-teacher-v27/) 提供 TensorFlow 原始分离网络与本地推理代码的数值核对方法。

## V29 至 V31 人声、组合权重与发声类型

在 V29、V30、V31 各目录运行 `python3 ../dog-teacher-v16/paired16.py .`，检查折外判断和报告一致性。[声音表示](../experiments/dog-teacher-v29/)附原始模型数值核验，[组合权重](../experiments/dog-teacher-v30/)附分组重抽样，[类型训练](../experiments/dog-teacher-v31/)附合并标签的逐窗校验。

## V32 至 V37 发声边界、录音阈值和标注核查

V32 至 V37 在各自目录运行 `python3 ../dog-teacher-v16/paired16.py .`。在 [V35](../experiments/dog-teacher-v35/) 另运行 `python3 frontier35.py` 复算按录音调阈值的理想界限。V32 使用冻结编码器的中间表示，V33 复用 V31 的训练特征。V34 和 V36 还提供了更换分折的重复结果。V37 的音频复听文字在 [audit37.csv](../experiments/dog-teacher-v37/audit37.csv)。

## V39 至 V47 补漏和前后文实验

V39 至 V47 在各自目录运行 `python3 ../dog-teacher-v16/paired16.py .`，其中 [V42](../experiments/dog-teacher-v42/) 只做错误分析，改用 `python3 diagnose42.py`。V39 依赖 V27 的声轨，V45 和 V46 分别重新裁切和遮挡音频。仓库只保留汇总结果与匿名复听结论。

## V49 至 V63 模型组合与逐窗判断

V49 至 V63 在各自版本目录运行 `python3 ../dog-teacher-v16/paired16.py .` 可复核逐窗变化。进入 [V60](../experiments/dog-teacher-v60/) 运行 `python3 interval_check60.py --end 63` 重新计算各组差值。安装 NumPy 后加 `--bootstrap` 可复算分组置信区间。[V56 试听表](../experiments/dog-teacher-v56/audit56.csv)仅为助手对训练录音的判断，尚未经人工独立确认。

## V65 至 V68 单条录音推理与复核

V65 至 V67 分别运行 `python3 ../dog-teacher-v16/paired16.py .`。V67 使用 `python3 tail67.py` 测试补查窗口。进入 [V68](../experiments/dog-teacher-v68/) 执行 `python3 reports68.py` 核对单条、整批复算与原有折外结果。实际处理新音频要先备齐各版的训练产物和预训练模型，仓库里没有这些权重。

## V48 和 V64

分别在 [V48](../experiments/dog-teacher-v48/) 和 [V64](../experiments/dog-teacher-v64/) 中执行 `python3 ../dog-teacher-v16/paired16.py .`。训练与模型复算需要各目录所述的预训练资源。

## V70 至 V77 家庭历史复测和犬声时间修正

V70、V71 和 V73 至 V77 都可从相应目录执行 `python3 ../dog-teacher-v16/paired16.py .`。进入 [V72](../experiments/dog-teacher-v72/) 运行 `python3 count72.py`，可用匿名逐窗判定复核历史复测。进入 [V75](../experiments/dog-teacher-v75/) 运行 `python3 runs75.py`，可重算连续错窗数。

## V78 至 V84 为什么要分开看两批家庭录音

从 [V78](../experiments/dog-teacher-v78/) 运行 `python3 check78.py --versions 78 80 84`，复核家庭校准后的逐窗统计。V81 的 `durations81.py` 重算犬声集在不同录音长度下的错误。V82、V83 分别用 `python3 ../dog-teacher-v16/paired16.py .` 检查。V84 的 `check84.py` 同时验证 V12 固定参数重测的匿名决定。V79 只做声学输入准备。

## V85 短录音复核

[复算步骤](../experiments/dog-teacher-v85/)使用 V29、V76 缓存和两个冻结的声音编码器。离线检查通过 V16、V60 核对预测差异与统计结果。

## V86 至 V89 重新检验原来的两批录音

从 V86 到 V89 的四个实验目录分别运行 `python3 check86.py`、`python3 reports87.py`、`python3 check88.py`、`python3 check89.py`。其中 V88 读取 V12 的原有逐窗决定，按新判定变化和预测锁定摘要重新计数。包含 NumPy 的环境还可运行 `python3 paired88.py` 复核分组区间。

## V90 至 V94 增加录音，检查错误是否减少

进入各版本目录，分别运行 `python3 check90.py`、`python3 verify91.py`、`python3 check92.py`、`python3 check93.py` 和 `python3 check94.py`。这些脚本使用公开计数和摘要，不访问音频。重做训练需要各版本说明中的原始数据及模型。

## V102 至 V103 每一阵犬声能否及时报警

在各实验目录运行 `python3 check102.py` 与 `python3 check103.py`。前者核对 6,720 组构造样例、参考分阵、旧模型覆盖和各分母。后者核对实时回放的通知计数与时间敏感性。运行原始实验的依赖见各目录说明。

## 阶段检查

从仓库根目录运行 `python3 tools/check_research.py` 可以单独核对后续新增的 V38、V69、V95 至 V101 和 V104 至 V114。该命令已加入 `python3 tools/check.py`。它使用标准库从公开结果复算计数、检查分母、配对变化、时间与声学前缀测试记录，不会下载数据或重新启动训练。V110 只要求已经完成的犬声整组回放。V113 读取本次复听的匿名记录。V114 从分组计数复算现成犬声检测器的逐窗、整条和分阵结果，详见[复核步骤](../experiments/dog-teacher-v114/REPRODUCE.md)。尚未完成的分支见[阶段总结](status.md)。
