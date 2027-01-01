# V54 用声音和文字的相似度区分犬声

同一个一秒窗，如果既像犬声又像人声或猫叫，能否降低它的报警分数？取窗口内与犬声词组最接近的时点，再比较容易混淆的提示词。犬声开发集的平均精度 AP 从 56.30% 升到 72.68%，家庭开发集从 62.54% 降到 59.92%。AP 衡量正例在排序中的位置，不能当作某条报警线上的精确率或召回率。[犬声排序](results/valid_prompts54.json) · [家庭排序](results/cal_prompts54.json)

|单个树模型，命中 / 误报 / 漏报|家庭扩充训练|犬声训练|
|---|---:|---:|
|[V24](../dog-teacher-v24/) 原始声学特征|739 / 113 / 112|842 / 70 / 66|
|只输入原始文字相似度|644 / 210 / 207|786 / 132 / 122|
|原特征加文字分数和分差|739 / 118 / 112|847 / 67 / 61|
|再加模型内部时间特征|735 / 120 / 116|848 / 66 / 60|

最后两项都加入已有组合后，家庭得到 737 / 112 / 114，犬声为 857 / 56 / 51。犬声的单模型改善没有保留到全系统中。[犬声](results/b54.json) · [家庭小训练集](results/w54.json) · [家庭扩充训练](results/w54more.json) · [分组重抽样](results/intervals54.json)

## 特征和复核

[提取器](encode54.py)使用 V12 固定的 [CLAP 权重](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433d6e97c127f64b2a1d6c0dcda8a)和 32 条提示。原始 16 kHz 音频按模型要求转换为 48 kHz。比较两个阶段的特征，每十秒分别有 64 和 32 个时间位置。按重叠比例投影到一秒窗，内部时间特征仍包含前后文，不等同于把一秒声音单独送入模型。脚本同时对照原始预处理与模型输出。

在本目录执行 `python3 ../dog-teacher-v16/paired16.py .` 即可复算匿名分类结果。完整重跑沿用 V12 文本向量、V24 特征和 V32 时间索引。将本版训练副本 `X54` 置于 `PYTHONPATH` 前面，在缓存工作区执行以下命令。

```sh
mkdir -p "$X54"/{results,models}
python "$X54/encode54.py" valid strong cal room weak animal extra
python "$X54/contrast54.py" valid cal
python "$X54/fit54.py" b54 w54 w54more record
```
