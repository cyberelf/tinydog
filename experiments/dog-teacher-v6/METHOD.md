# 评测方法与复现

本次以犬声是否出现为二分类目标。精确率衡量报出的犬声有多少是真的，召回率衡量实际犬声检出了多少。F1 是二者的调和平均数。每个方案对所有来源使用同一阈值，结果按数据集分别统计，目标是两项都达到 95%。

## 录音和分组

采样率为 16 kHz，输入是单声道。每个窗口 1 秒，步长 0.5 秒，极短的单条输入补零。与标注有任意正时长交集即记阳性，包含跨边界的叫声。Barkopedia 使用 dog 和 dog_noise，DCASE 使用 Dog。相邻的两个窗口可能来自同一声犬叫。模型每次读取最多 10 秒，长音频切成相互重叠的块，每个窗口仅计分一次。补检另外读取同文件前后各 5 个窗口的分数。两种方案都可以用到未来声音，属于离线检测。

| 数据 | 文件数 | 窗口数 | 含犬声窗口 | 本次用途 |
|---|---:|---:|---:|---|
| Barkopedia 训练 | 1,268 | 13,179 | 6,788 | 拟合新模型 |
| DCASE 训练 room | 886 | 16,673 | 3,284 | 拟合新模型 |
| DCASE 训练 extra | 1,871 | 35,416 | 0 | 困难负例，包含全部可用清单 |
| Barkopedia 验证 | 200 | 1,903 | 908 | 选轮次、组合、校准 |
| DCASE 训练 cal | 591 | 11,168 | 556 | 选轮次、组合、校准 |
| Barkopedia 历史测试 | 345 | 3,494 | 1,805 | 复测 |
| DCASE 真实家庭 | 997 | 18,724 | 1,851 | 复测，原始数据的官方验证集 |

本地划分使用频道、视频 ID 和清单中的哈希核对。两套历史复测都已在之前的版本上看过。家庭校准集 591 段中有 589 段带 Speech 标注，只有 70 段含犬声，分布与家庭复测不同。开发指标用于选择方案，不能当作独立成绩。

[公开 DCASE 模型的附加训练清单](https://github.com/CPJKU/cpjku_dcase24/releases/download/files/external_audioset_strong_train.tsv) 中有 560 段与 cal 的源视频和起始点相同，另有 57 段与家庭复测相同。上游实际训练过程无法完全核实，复测另列排除已知交集的 940 段。即便排除，仍无法证明基础编码器从未见过这些来源。详见 [来源核对](results/audit.json) 和 [已知交集](results/known_overlap.json)。模型推理不使用文件名、频道、数据来源、真实猫声或人声标注。

## 第一轮

1. 复用 V4 独立版和 V5 主模型，在原始波形和增益归一化波形上计算分数。增益按整块均方根幅值调整到 0.10，峰值不超过 0.975，最大放大 25 倍。采用同一个 V4 和 V5 权重组合。
2. 用冻结的 ATST-F、fPaSST 表示训练三组时序神经网络。每组训练 8 轮，每轮 80 批，每批 32 个音频块。两组只用通用表示，另一组增加家庭 ATST 的 10 类声音分数。新网络以间隔不同的相邻帧为输入，联合学习 20 毫秒犬声、猫声、人声，以及半秒和整秒犬声判定。额外训练两组 CatBoost，各训练 400 棵树，在开发集选择保留的树数。
3. 引入 CPJKU 公开的 ATST、fPaSST、BEATs 三套家庭声音事件模型。读取第二阶段教师参数，按 10 秒生成 156 组声音类别分数。使用本地实现的推理代码与半精度权重，未对上游所有运行环境逐位复核。通用方案的判定不涉及这三套家庭模型分数，当前实验程序为便于对照会一次计算两套方案。
4. [组合搜索](results/candidates.json) 比较 13 个通用候选和 11 个加入家庭声音的候选。对需要学习组合系数的候选，按频道或视频分五折，用另四折拟合校准器。基础模型选轮次仍使用开发集。选中的是固定加权组合。每个候选在两批开发数据上共用一个门槛，依据两项指标中的较低值、F1 和平均精确率选择。详见 [组合实现](decision.py)、[参数冻结](results/frozen.json) 和 [结果封存](results/predictions.json)。
5. 测试音频可预先提取无标签特征。在固定模型和阈值后才合成完整分数，保存并计算两批预测文件的哈希后再关联标签。历史整段分析采用另行在开发集选择的整段阈值，窗口与整段指标不能混用。结果区间以 84 个频道或各个家庭视频为单位做 3,000 次配对自助抽样。区间只反映给定模型及样本来源的抽样波动。

## 追加实验

查看首轮误差后，另外比较只改门槛、相同门槛下不做补检、相邻窗口补检三种方案，首轮结果保留不变。只用开发集搜索了 192 种组合。每个候选可提高以下情况的得分，即前后都有犬声、单侧接近犬声、附近有多次犬声，或者其他模型同时确认犬声。选中的两个非零系数是前后窗口都检出犬声的证据 0.10 和附近多次出现的证据 0.32。相邻窗口限于同一录音，补检不会跨文件。对只调阈值的方案和补检方案，开发集要求 Barkopedia 精确率至少 90%、召回率至少 92%，再按两域 F1 和偏重召回的 F1.5 选择。以上是搜索约束，最终验收仍按双 95%。

追加真实结果属于探索性复测。另按文件名的固定哈希顺序从 DCASE 合成验证集选 768 段做对照。合成素材可能重复，外部模型也可能用过该基准做验证，不把合成结果视作第三批独立实录。[追加规则](context.json) 与 [追加评测](results/second_metrics.json) 单独保留。结果中的排序诊断遍历不同分数切点，相同分数一起处理，仅用于判断调门槛的潜力，没有将复测最优门槛回填给交付模型。

前置过滤使用上一版已冻结的波形和频谱打分。逐窗模拟按原始音频得分拒绝窗口。按块模拟只在整块所有负责窗口都被拒绝时跳过整块，保持上下文完整。两者都是重放结果，节省的块数不能直接换算成时延或耗电量。

## 使用方法

在本目录下，以 Python 3.11 和 requirements.txt 中的依赖运行。输入 WAV 或 soundfile 支持的音频，推理过程离线。需要经常调用时可复用 inference.Detector。返回值是分数，不能当作概率。

```bash
python inference.py /path/to/recording.wav --mode temporal
python inference.py /path/to/recording.wav --mode expanded
python inference.py /path/to/recording.wav --mode tuned
python inference.py /path/to/recording.wav --mode general
python evaluate.py --check
python second.py --check
```

默认使用 CPU，添加 --device mps 可在支持的本机上使用 Metal。运行时校验随附的模型文件。首轮默认模式 primary 对应 expanded。逐窗输出起止时间、分数和二分类判定。测试集的完整预测可通过 results 下的 NPZ 文件读取，追加实验与首轮窗口顺序相同。

完整重训可在外置盘挂载后运行下列命令，目标目录必须尚不存在。脚本使用独立临时目录并在退出时清理。复用随附的基础编码器、V4/V5 模型、公开家庭模型和历史前置打分，重新拉取音频并训练本轮新增部分。音频和下载缓存不在交付包内。GPU 数值、依赖版本和外部数据可用性会影响重跑结果。复核既有分数无需重训或下载。

```bash
DEVICE=mps bash reproduce.sh "$HOME/workspace/dog-teacher-v6-replay"
```

## 数据与权重

- [Barkopedia 犬声检测](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection) 和 [DCASE Task 4](https://huggingface.co/datasets/wangxu26/dcase-task4)。版本号与内容校验在 fetch.py、newdata.py 及 results/sources.csv。
- [PretrainedSED](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1) 基础权重来自本地 V4/V5，附有原项目许可。原始哈希记录于 backbone.py。
- [CPJKU 2024 项目](https://github.com/CPJKU/cpjku_dcase24/tree/9b5cb78bbbc4df8ac8e5a4b91463b3535b061748) 的[公开检查点](https://github.com/CPJKU/cpjku_dcase24/releases/tag/files)。对 atst、passt、beats 的 stage2 检查点只下载并校验所用教师张量及必要的目录项。convert.py 也可从相应完整检查点提取参数，转换后文件的哈希保存在 selection.json。上游资源的使用与分发条件以各自来源为准。
