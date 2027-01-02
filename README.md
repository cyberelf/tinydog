# TinyDog · 犬声检测实验

从能装进 ESP32 的整数 C 代码，到使用长上下文的离线教师模型。支持逐窗判断犬声，也可用 V10 定位完整发声区间。经典 ESP32 上用逐窗平衡准确率（BA）选择模型，再分别评估及时报警和完整录音，给后续犬声分析保留起声、停顿和结尾。各版本保留当时的目标和结果。

**[当前进展](docs/status.md) · [V1–V114 逐版回顾](docs/versions.md) · [研究历程](docs/history.md) · [离线自检和运行](docs/replay.md) · [ESP32 V5 接入](experiments/dog-esp32-v5/REPRODUCE.md) · [H2 整数版](experiments/dog-heuristic-v2/esp32/) · [历史实验源码](experiments/)**

```sh
git clone https://github.com/cyberelf/tinydog.git
cd tinydog
python3 tools/check.py
python3 tools/detect.py mono16.wav --size micro
```

快速检测使用 H2 整数 C 版，输入为 16 kHz 单声道 16 位 PCM WAV。需要 Python 3.11+ 和 C11 编译器。离线教师与端侧检测器是不同模型，精度与计算成本差别很大。

## ESP32 V5 · 减少背景误触发，尽量录全一阵犬声

[连叫确认试验](experiments/dog-esp32-v5-post/)发现，要求 3 秒内至少两窗命中，DCASE 背景报警从 365 次降到 247 次，但起声 1 秒内收到新报警的犬声从 112 阵降到 43 阵。相邻窗有一半重叠，一声也能命中多窗。

[整阵采集原型](experiments/dog-esp32-v5-capture/)允许一次高分直接确认，也接受最近五窗中至少三窗达到普通门槛且当前窗命中。回取 3 秒音频，录制期间把结束时间延至最后一次命中后 1.5 秒。DCASE 完整保留 **179/190 阵**，背景报警从 365 次降至 291 次，1 秒内有新报警的为 111 阵。DESED 去重组完整保留 **116/127 阵**。这些是历史录音回放结果，固件通过模拟器自检，仍需实板和家庭长时验证。

[规则对照](experiments/dog-esp32-v5-post/results/summary.csv) · [录音模块](experiments/dog-esp32-v5-capture/capture.hpp) · [串口接收](experiments/dog-esp32-v5-capture/receive.py) · [设备自检记录](experiments/dog-esp32-v5-capture/results/device.json)

## ESP32 V5 · 家庭版在两组历史录音上的 BA 都超过 90%

[V5 的 59 个候选和 5 套固件](experiments/dog-esp32-v5/)中，家庭专用版用同一门槛在 DCASE 和 DESED 去重组取得 90.55% 和 91.87% 的逐窗 BA。两组的精确率只有 47.21% 和 51.01%，还不宜直接用来推送报警。跨场景通用版在 Barkopedia 与 DCASE 的等权均值为 85.20%。56.4 KiB 小型版均值 80.89%，比相同大小的 V4 提高 0.66 个百分点。

[计数与门槛](experiments/dog-esp32-v5/results/summary.csv) · [配对区间](experiments/dog-esp32-v5/results/paired.json) · [复算和部署](experiments/dog-esp32-v5/REPRODUCE.md)

## 平衡准确率 · 重算离线模型与 ESP32 V1 至 V4

[历史结果和门槛对照](docs/balanced-accuracy.md)覆盖 20 个端侧候选。按 Barkopedia 和 DCASE 两组各占一半计算，离线 V11 分场景方案为 94.59%，ESP32 V1 通用版为 84.75%。只用开发集按 BA 重选一个门槛后，V1 通用版变为 84.77%，家庭录音多检出 189 个正窗，也多误报 547 窗。各版固件未改动。[全部逐窗计数](docs/balanced-accuracy.csv) · [复算脚本](tools/score_ba.py)

## ESP32 V4 · 同样大小的模型，家庭录音少报错 45 窗

[V4 的八组对照](experiments/dog-esp32-v4/)沿用 56.4 KiB 的 V3 k64 学生模型。训练时向 V2 精简版学习声学特征和分类分数，同时提高困难负样本权重。DCASE 家庭录音的逐窗精确率和召回率从 57.81% 和 59.59% 提到 60.06% 和 61.75%，少误报 45 窗，少漏检 40 窗。按犬吠发生后 1 秒内报警计，两版均命中 90/190 阵。V4 未达到双 90%。八套固件通过模拟器自检，实机表现待测。

[逐窗与事件复测](experiments/dog-esp32-v4/results/report.json) · [配对比较](experiments/dog-esp32-v4/results/paired.json) · [复算和部署](experiments/dog-esp32-v4/REPRODUCE.md)

## ESP32 V3 · 设备端去掉 YAMNet

[四档模型实测](experiments/dog-esp32-v3/)中，56.4 KiB 的自研网络比 V2 精简版省 81% 的模型空间和 88% 的卷积乘加，Barkopedia 和 DCASE 的逐窗 F1 分别为 80.40% 和 58.69%。增至 250.4 KiB 后，分别为 80.83% 和 59.97%，仍低于 V2 精简版的 85.80% 和 66.52%。本轮保留训练阶段的教师监督。四款固件通过模拟器自检，实机效果待测。

[选择过程](experiments/dog-esp32-v3/results/development.json) · [同一门槛复测](experiments/dog-esp32-v3/results/report.json) · [复算和部署](experiments/dog-esp32-v3/REPRODUCE.md)

## ESP32 V2 · 更小的流式模型

[本轮实验](experiments/dog-esp32-v2/)将精简版模型从 445.4 KiB 压到 295.9 KiB，张量区预留从 164 KiB 降到 108 KiB。四个固件均通过经典 ESP32 模拟器自检，仍需实机验证。**逐窗双 90% 尚未达到。**

犬声专用版在 Barkopedia 的精确率和召回率为 86.76% 和 87.15%。家庭专用版在 DCASE 为 74.85% 和 72.02%，比 V1 少误报 70 窗、多漏报 45 窗。两者是不同固件。V2 通用版在 DESED 去重子集上有进步，Barkopedia 和 DCASE 上仍是 V1 通用版更好。

[同一门槛逐窗结果](experiments/dog-esp32-v2/results/report.json) · [与 V1 配对比较](experiments/dog-esp32-v2/results/paired.json) · [复算和部署](experiments/dog-esp32-v2/REPRODUCE.md)

## ESP32 V1 · 通用模型和精简模型

[首轮端侧实验](experiments/dog-esp32-v1/)用过去的声音辅助判断当前一秒，每半秒更新。使用固定门槛，通用版在 345 条 Barkopedia 录音上的精确率和召回率为 87.36% 和 85.37%，在 997 条 DCASE 家庭录音上为 71.29% 和 69.91%。**仍未达到双 90%。** 精简版的模型从 1,357,200 B 缩到 456,072 B。四个固件通过 ESP32 模拟器自检，实机速度和丢帧情况待测。

[固件和构建步骤](experiments/dog-esp32-v1/REPRODUCE.md) · [逐窗复测与报警计分](experiments/dog-esp32-v1/results/report.json) · [误报与漏报分析](experiments/dog-esp32-v1/results/errors.json)

## V114 现成犬声检测器换一批录音后表现怎样

[跨来源复测](experiments/dog-teacher-v114/)复现了 BEATs 在原犬声开发集上的逐窗精确率 97.15%、召回率 97.58%。同一门槛用到 520 条室外录音，精确率降至 6.34%，召回率 93.28%。先筛选再分离声音，逐窗结果为 78.86% 和 79.88%。按一阵犬声只需命中一次计，这条流程命中 123/176 阵，多报 85 次。全程使用固定权重和门槛，未计实时延迟，也未使用项目家庭录音集。

## 阶段总结 · 2027 年 1 月 1 日

此前 95% 目标的实验已暂停。**犬声和家庭录音尚未同时达到精确率、召回率各 95% 的目标。** [查看阶段总结、完整数字与暂停位置](docs/status.md)。

新实验按一阵犬声计分。犬声开发集 149 阵中，[V105](experiments/dog-teacher-v105/) 在 1 秒内命中 107 阵，产生 41 次未配对报警。[V111](experiments/dog-teacher-v111/) 在两组家庭开发录音中分别命中 53/112 和 87/127 阵。以上数字未计入推理时间，不能与历史逐窗成绩直接比较。

[单路 CPU 计时](experiments/dog-teacher-v110/) · [盲听与标注复核](experiments/dog-teacher-v113/) · [离线模型组合](experiments/dog-teacher-v100/)

## V102 至 V103 每一阵犬声能否及时报警

建议把[一次报警](experiments/dog-teacher-v102/)作为产品验收单位，保留历史逐窗结果。安静满 1.5 秒再算新一阵。要求一秒内的报警精确率和召回率分别达到 95%，所有阵中至少 90% 在半秒内报出。旧系统能听到后面的声音，无法据此证明满足时限。[第一组实时回放](experiments/dog-teacher-v103/)每 100 毫秒只检查刚听到的声音，尚未达标。

## V90 至 V94 增加录音，检查错误是否减少

[新增训练材料](experiments/dog-teacher-v90/)来自 547 个上传者，共 1,478 条。用 [V91](experiments/dog-teacher-v91/) 区分整条录音有无犬声，精确率 95.32%，召回率 92.76%。这是新增训练材料按上传者分折的结果。家庭录音里，依靠整条判断修改局部报警仍然损失了命中。[联合训练](experiments/dog-teacher-v92/) · [逐帧特征](experiments/dog-teacher-v93/) · [多模型复核](experiments/dog-teacher-v94/)

## V86 至 V89 重新检验原来的两批录音

[V88 复测](experiments/dog-teacher-v88/)固定 V87 的家庭和犬声分支，保留原始标注与一秒窗口。**两批均未同时达到 95%。**

|逐窗计分|精确率|召回率|命中 / 误报 / 漏报|
|---|---:|---:|---:|
|家庭 997 条|93.28%|90.01%|1,666 / 120 / 185|
|犬声 345 条|91.59%|93.57%|1,689 / 155 / 116|

[整条复核](experiments/dog-teacher-v86/)在开发阶段减少了连续误报，在原目标上取消了 7 个误报和 23 个命中。[单条运行方式](experiments/dog-teacher-v87/) · [错误分析](experiments/dog-teacher-v89/)

## V85 短录音复核

[两种编码器](experiments/dog-teacher-v85/)在犬声开发集上用整条和局部意见一致的结果复核短录音。错窗从 96 个降到 94 个，精确率 94.63%，召回率 95.04%。

## V78 至 V84 为什么要分开看两批家庭录音

[666 条历史开发录音上的校准](experiments/dog-teacher-v78/)按声音来源分组留出，V67 校准后精确率 96.27%、召回率 96.45%。这批录音较容易，[旧版 V12 用同样方法](experiments/dog-teacher-v84/)也能达到 95.98% 和 96.07%。原目标的 997 条家庭录音后续在 [V88](experiments/dog-teacher-v88/) 另行复测。 犬声开发集加入新分类器后，错误总数仍未低于 96。

## V70 至 V77 家庭历史复测和犬声时间修正

同一秒只计一次。[692 条历史家庭录音](experiments/dog-teacher-v72/)上的固定 V68 命中 1,059 窗、误报 56 窗、漏报 38 窗，精确率 94.98%、召回率 96.54%。排除已知来源风险后，666 条录音为 94.85% 和 96.45%。[犬声开发集 V76](experiments/dog-teacher-v76/) 的两项为 94.52% 和 94.93%。这些实验均未重测原目标的 997 条家庭录音和 345 条犬声录音。

## V65 至 V68 单条录音推理与复核

[单条录音推理 V68](experiments/dog-teacher-v68/)使用与训练分开的判定程序。把所有文件改成同名，屏蔽标注，再用通用声学缓存重算 13,071 窗，判定完全一致。家庭开发集逐窗精确率 87.16%，召回率 86.96%。犬声开发集为 94.30% 和 94.71%。两项都还未达到双 95%。

## V49 至 V63 模型组合与逐窗判断

[犬声开发集](experiments/dog-teacher-v51/)加上人声特征和发声时间校正，误报从 54 窗降到 52 窗，漏报从 51 窗降到 48 窗。[家庭开发集](experiments/dog-teacher-v52/)的逐窗错误最少降到 211 个，但这个组合在另一批只有整段标签的家庭录音中多误报 1 条。另附[复听时间](experiments/dog-teacher-v56/)和[分组重抽样复算工具](experiments/dog-teacher-v60/)。

## V39 至 V47 补漏和前后文实验

[错误分析](experiments/dog-teacher-v42/)显示，家庭开发集漏报 111 窗，其中 45 窗来自整条漏掉的 9 条录音。另有 66 窗落在已检出部分犬声的录音里。[用相似录音补漏](experiments/dog-teacher-v40/)找回 4 窗，全部来自同一组。[遮住当前一秒](experiments/dog-teacher-v46/)后仍能凭前后文猜出不少犬声，这也有助于解释两声之间的误报。

## V32 至 V37 发声边界、录音阈值和标注核查

[微调时序网络](experiments/dog-teacher-v32/)和[估计距发声边界的时间](experiments/dog-teacher-v33/)能改善部分单模型，合并后未稳定获益。家庭开发集的 225 个错误窗中，30 个离标注判定边界不超过 100 毫秒。[按录音校正分数](experiments/dog-teacher-v36/)在主分折中少误报 6 窗，漏报不变。另附[复听和时间偏移检查](experiments/dog-teacher-v37/)。

## V29 至 V31 人声、组合权重与发声类型

[人声编码器](experiments/dog-teacher-v29/)让犬声开发集多命中 3 窗，同时多误报 1 窗。[调整组合权重](experiments/dog-teacher-v30/)和[区分发声类型](experiments/dog-teacher-v31/)也在两批录音上做了对照。截至这组开发实验，逐窗精确率和召回率仍未同时达到 95%。

## V27 至 V28 分离声源和复听共错窗口

[分离声源](experiments/dog-teacher-v27/)可以找出被人声盖住的短吠，直接用分离后最高分报警也会放大误报。[多组模型的共同错误](experiments/dog-teacher-v28/)中，家庭开发集有 103 窗被十组方法同时判错。保留原来的时间标注，另附 15 条录音的复听记录。

## V26 只有整段标签的家庭录音怎么用

[训练和复核结果](experiments/dog-teacher-v26/)比较了整段标签、旧模型定位结果和两者结合的训练方式。新增 2,116 条家庭训练录音后，CatBoost 单模型多命中 2 个窗口，也多误报 2 个窗口。误报和漏报没有同时降低。结果来自折外开发数据。

## V22 至 V25 把喘气、人声干扰和边界误差分开检查

[犬声预训练](experiments/dog-teacher-v22/)给犬声开发集多找回 1 窗，也多误报 1 窗。[玩耍录音](experiments/dog-teacher-v23/)显示模型容易把说话和喘气混淆。[加入 94 只狗的声音](experiments/dog-teacher-v24/)后，家庭组合模型少误报 1 窗，漏报数没变。[按 100 毫秒推算发声边界](experiments/dog-teacher-v25/)也未减少短重叠漏报。

以上均为离线开发实验，逐窗目标仍是精确率和召回率同时达到 95%。保留原始时间标签和全部开发分折，历史测试结果仍见 V12。

## V19 至 V21 加入真实玩耍录音，比较不同的时间窗口

[V19 家庭逐窗检测](experiments/dog-teacher-v19/)用人犬互动录音补充训练，开发集精确率 86.99%，召回率 87.19%。[V20 犬声检测](experiments/dog-teacher-v20/)加入整段相似度，复查邻近边界后，开发集精确率 94.07%，召回率 94.38%。[V21](experiments/dog-teacher-v21/)先判半秒再合并，没有同时降低两类错误。

这三版按原始时间标签计分。按录音关联组或频道重抽样后，几项主要改进的区间仍包含零。以上都是离线开发实验，历史测试仍以 V12 为准。

## V16 至 V18 检查整段判断、重复犬声和边界

[V16](experiments/dog-teacher-v16/) 用音频大模型的特征辅助判断家庭录音，开发集逐窗精确率 86.77%，召回率 87.07%。[V17](experiments/dog-teacher-v17/) 把家庭声和犬吠联合训练，未改善组合。[V18](experiments/dog-teacher-v18/) 在较确定的发声前后复查边界，犬声开发集找回 3 窗，多报 1 窗，精确率 93.87%，召回率 94.38%。家庭开发集使用相同规则没有变化。这些都是开发集实验，历史复测还保留在 V12。

## V14 与 V15 先查重，再比较发声边界

[V14](experiments/dog-teacher-v14/) 在局部波形查重后重新训练。家庭开发集逐窗精确率 86.65%，召回率 86.96%。[V15](experiments/dog-teacher-v15/) 在同一批犬声开发录音上比较多种输入。加入人声特征后，1,903 个窗口只改对一个误报，精确率与召回率均为 94.05%。尚未达到双 95%。两版均没有重测历史集。

## V13 开发集实验

V13 在家庭开发集上逐窗精确率为 87.02%，召回率为 87.43%。在犬声开发集上分别为 93.85% 和 94.05%。这一轮没有重测历史测试集。下表仍列出 V12 及更早的历史复测结果。[听审与方法](experiments/dog-teacher-v13/) · [复算与训练](experiments/dog-teacher-v13/REPRODUCE.md)

## V12 改进背景识别和发声定位

家庭录音逐窗精确率 89.84%，召回率 94.60%。犬声集精确率 92.07%，召回率 93.24%。与 V11 的差距处于抽样波动范围内。两套离线模型均未达到双 95%。[方法与录音核查](experiments/dog-teacher-v12/) · [复算和训练](experiments/dog-teacher-v12/REPRODUCE.md) · [误差来源](experiments/dog-teacher-v12/results/errors.json)

## V11 结合整段声源与逐窗判断

家庭录音相对 V9 少了 41 个误报窗和 10 个漏检窗。犬吠专用模型在另一批录音上也有小幅提升，两个分支均未达到双 95%。[方法与误差](experiments/dog-teacher-v11/) · [复核和运行](experiments/dog-teacher-v11/REPRODUCE.md) · [匿名计数](experiments/dog-teacher-v11/results/metrics.json)

## V10 完整发声片段

[训练与取舍](experiments/dog-teacher-v10/) · [切分时间轴（下载后打开）](experiments/dog-teacher-v10/results/comparison.html) · [推理与复算](experiments/dog-teacher-v10/REPRODUCE.md)

V10 使用整段标注训练，再从波形预测起止时间。在 997 份家庭录音的 502 段标注中，按时间交并比至少 0.5 一对一匹配，V9 加峰谷切分命中 226 段，V10 命中 336 段，逐段 F1 从 44.98% 升至 56.19%。V10 会把部分连叫拆开，家庭逐窗 F1 降至 85.75%。逐窗任务保留 V9，完整片段任务单独报告 V10。

## 逐窗结果

家庭录音里有 136 段含犬声标注，V12 在其中 133 段发出了报警。主指标仍按一秒窗口打分，精确率和召回率没有同时达到 95%。

|评测与模式|精确率|召回率|F1|误报|漏检|
|---|---:|---:|---:|---:|---:|
|家庭 997 段 · V6 补检|88.12%|82.17%|85.04%|205|330|
|家庭 997 段 · V8 补全训练标签|87.93%|93.30%|90.54%|237|124|
|家庭 997 段 · V9 主模式|87.57%|94.38%|90.85%|248|104|
|家庭 997 段 · V9 精确率优先|93.85%|84.98%|89.20%|103|278|
|家庭 997 段 · V10 整段转逐窗|85.70%|85.79%|85.75%|265|263|
|家庭 997 段 · V11 家庭分支|89.46%|94.92%|92.11%|207|94|
|家庭 997 段 · V12 家庭分支|89.84%|94.60%|92.16%|198|100|
|Barkopedia 345 段 · V8 犬吠专用|90.87%|92.13%|91.50%|167|142|
|Barkopedia 345 段 · V10 整段转逐窗|92.02%|92.63%|92.32%|145|133|
|Barkopedia 345 段 · V11 犬吠分支|92.16%|93.13%|92.64%|143|124|
|Barkopedia 345 段 · V12 犬吠分支|92.07%|93.24%|92.65%|145|122|

Barkopedia 和家庭集的标签范围有差异，表中分支按部署场景预先指定。两批数据均已用于多轮研究，结果属于历史复测。家庭集排除 75 段已知上游训练来源重合后，V12 家庭分支 F1 为 92.07%。听审未改动任何评测标签。

**[交互对照图（下载后打开）](experiments/dog-teacher-v8/results/comparison.html) · [V8 / V9 对照与局限](experiments/dog-teacher-v8/) · [62 段录音核查](experiments/dog-teacher-v8/audit/) · [训练命令](experiments/dog-teacher-v8/REPRODUCE.md)**

执行 `python3 experiments/dog-teacher-v8/replay.py`、`python3 experiments/dog-teacher-v10/replay.py`、`python3 experiments/dog-teacher-v11/replay11.py` 和 `python3 experiments/dog-teacher-v12/replay12.py` 即可核对各轮分数，无需录音或第三方权重。

代码归档不上传原始录音、第三方权重或历史训练产物。要核对数据、权重依赖和历史评测限制，请先读[运行说明](docs/replay.md)。各版本按本次归档时间分别提交，实验过程见[研究记录](docs/history.md)。
