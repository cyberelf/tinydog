# V62 犬猫声音能分清，是否就能排除家庭误报

[Dan Suh 的 BarkMeowDB](https://zenodo.org/records/3563990) 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。使用 v0.2 归档，摘要及下载方式见 [pool62.py](pool62.py)。录音只在本地解码、重采样、查重和提取特征。仓库不分发音频。

原有 46 条犬声和 50 条猫声。沿用 V14 局部波形查重，在 17 个现有分区里发现 5 条较宽范围的匹配，4 条关联保留的公开评测分区，1 条关联动物训练分区。再检查新录音间的相似度。较宽范围匹配或相关系数绝对值达到 0.9 的候选从新增数据一侧排除，共去掉 7 条。保留 [43 条犬声和 46 条猫声](results/pool62.json)，旧评测集保持不变。

## 结果

基于整段、局部、隐藏层、文字查询及另一个音频编码器构造五种相似度。训练核岭回归，按整段输出犬猫倾向。小样本库中五种表示都能在固定无标签标准化参数下留一分对 89 条。环境声在这个二选一任务里没有单独的位置。

[家庭开发集](results/cal_diagnostic62.json)的等权分数把 23 条标猫且无犬声的录音中 21 条判向猫，同时把 510 条未标犬声的录音中 469 条判向狗。后一个分母包括那 23 条猫声。这个分数只作为整段组合的补充。

|加入局部表示 `patch`|原命中 / 误报 / 漏报|加入后命中 / 误报 / 漏报|
|---|---:|---:|
|[犬声逐窗](results/voice62.json)|857 / 54 / 51|858 / 53 / 50|
|[家庭逐窗](results/home62.json)|740 / 114 / 111|740 / 114 / 111|
|仅整段标注的家庭录音，按条计|189 / 5 / 2|189 / 4 / 2|

这是多种表示中的一项开发对照。[配对区间](results/intervals62.json)按录音组或频道估计，不能由犬猫留一结果推算家庭犬声精确率。

## 复算和训练

在本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。训练时在已有 V14 查重索引、V54、V58 编码器及 V61 分数组合的工作区，将本版空输出副本 `X62` 加入 `PYTHONPATH`。

```sh
mkdir -p "$X62"/{results,models}
python "$X62/pool62.py" prepare audit
python "$X58/encode58.py" species62 --device half
python "$X54/encode54.py" species62
python "$X62/species62.py" bank valid cal weak
python "$X62/check62.py"
```
