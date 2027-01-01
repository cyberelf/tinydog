# V71 用真实环境里的长录音补充犬声

新增 49 条环境录音，约 97 分钟。单分类器和原系统分别对照后，整套系统的犬声误报没有减少，家庭误报最多减少 2 窗，但少检出 1 窗。把两个经筛选的分类器同时加入后，家庭漏报反而增加 5 窗。

## 先查录音

来自 Luca Fredianelli、Francesco Artuso、Geremia Pompei、Gaetano Licitra、Gino Iannace 和 Andaç Akbaba 的 [DataSED](https://zenodo.org/records/15346092)，另见[数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12572321/)。按来源的 CC BY-NC-SA 4.0 条款做非商业研究。仓库不附音频、原标注表或训练权重。

[读取索引](archive71.py)先固定归档目录的校验值并取得两套标注。[选取](pool71.py)在多声源表中出现犬吠或嚎叫、且两张表都没有标记音乐的 51 条录音，只取需要的文件。解码后转为单声道 16 kHz。[波形筛查](screen71.py)发现一对内部匹配，两条都排除。余下 11,559 窗，多声源表标正 2,847 窗，单声源表标正 2,615 窗。[筛查统计](results/source71.json)

多声源表中 247 个原始区间的时长中位数为 2.24 秒，最长 103 秒，筛查后保留 240 个区间。仅落在超过 10 秒区间、未被更短区间覆盖的 1,313 个阳性窗里，已有树模型和 V70 检测器都没报的有 163 个。这个数只能用来找复听样本。[两个检测器的对照](results/review71.json)

[抽取](picks71.py)排除疑似含音乐的片段，打乱 8 条录音，先听每条 5 秒，再核对中心一秒。四个长区间内的低分中心窗均没有听到明确犬吠。三个高分中心窗在复听时都能听到犬声，其中有的第一遍把起点估晚了。两张表不一致的一例仍难判断物种。这是助手对定向挑选片段的听感，无法估算全库标注准确率。[复听记录](audit71.csv)

## 训练对照

只改新增训练数据。`poly` 使用全部多声源时间标注，`heavy` 把新增样本权重从 0.12 调到 0.5，`mono` 使用单声源表。`agree` 排除两张表不一致的窗口。`short` 保留原阴性窗和至少有一段不超过 5 秒的标注覆盖的阳性窗。`supported` 还允许两个固定检测器中至少一个确认的长区间阳性窗。后两种方法对其余阳性窗不计算损失。`joint` 把 `short` 和 `supported` 两个分类器一同加入原系统。

|整套系统，命中 / 误报 / 漏报|犬声开发集|家庭开发集|
|---|---:|---:|
|原系统|857 / 54 / 51|740 / 114 / 111|
|poly|857 / 56 / 51|739 / 112 / 112|
|heavy|858 / 55 / 50|738 / 113 / 113|
|mono|858 / 55 / 50|738 / 113 / 113|
|agree|858 / 56 / 50|738 / 112 / 113|
|short|857 / 56 / 51|736 / 114 / 115|
|supported|857 / 55 / 51|738 / 113 / 113|
|joint|857 / 55 / 51|735 / 114 / 116|

[犬声详表](results/b71.json) · [家庭详表](results/w71.json) · [按来源重抽样](results/intervals71.json)。所有方案在原始开发录音上按一秒窗、半秒步长计分，未按听感改标。

## 复算

在本目录执行 `python3 ../dog-teacher-v16/paired16.py .`。重新训练需要 V11、V14、V24 和 V70 工作区及原数据，按顺序执行以下命令。下载前请确认符合来源条款。

```sh
python "$X71/archive71.py"
python "$X71/pool71.py"
python "$X71/screen71.py"
python "$S/encode11.py" field71 --device mps --v8 "$A" --assets models
python -c 'from apply11 import features;features("field71",["basic","compact","additional"])'
python "$X70/encode70.py" field71 --device mps --batch 6
python "$X71/review71.py"
python "$X71/picks71.py"
python "$X71/fit71.py" b71 w71 record
```
