# V85 用两个声音编码器复核短录音

在同一批 1,268 条训练录音上，分别给 Whisper-small 和 Audio Flamingo 3 的 AF-Whisper 训练线性分类器。两者都提取四层特征，同时判断整条录音和每一个窗口。开发集为 200 条、41 个频道、1,903 个窗口，其中 908 个有犬声。

|犬声开发集|命中|误报|漏报|精确率|召回率|
|---|---:|---:|---:|---:|---:|
|Whisper-small 单独判断|818|101|90|89.01%|90.09%|
|AF-Whisper 单独判断|824|91|84|90.05%|90.75%|
|沿用 V76|862|50|46|94.52%|94.93%|
|用 Whisper-small 复核 V76 的部分决定|863|49|45|94.63%|95.04%|

最后一行是 [82 组结果](results/valid85.json)中错误总数最少的方案之一。只在时长不超过五秒、整条和局部的复核分数同号且绝对值均大于 1、复核与 V76 意见不同时，给原始分数加上局部的 0.45 倍和整条的 0.20 倍。加权前限制分数幅度。最终涉及六个频道的决定变化。分组重抽样两万次，F1 提高 0.11 个百分点，95% 区间为 −0.16 至 +0.46 个百分点，仍可能没有改善。区间没有校正多次比较。精确率还没有达到 95%。

## 校验与复算

1. [下载程序](asset85.py)只获取 NVIDIA [固定版本的声音编码器](https://huggingface.co/nvidia/audio-flamingo-3/tree/ee26c58423988d7d7cda7b85dd3ce5d97ee8753d/sound_tower)。本次用于非商业研究，使用前请核对[模型卡和许可](https://huggingface.co/nvidia/audio-flamingo-3)。全程没有加载语言模型，不能排除预训练接触过部分声音。
2. 用两条合成波形检查预处理和第 8、16、24、32 层输出。[数值检查](results/proof85.json)中，混合精度和半精度的最大相对偏差均超过 0.025。改用全精度计算后最大相对偏差约 0.0000413。保存的中间特征沿用 V29 的时间对齐规则。
3. [训练](probe85.py)复用 V82 的分类器。每一层分别计算局部均值和峰值，整条再加标准差。先对两种正则强度的线性支持向量机参数取均值，再对多个层的结果求平均。[评分](grade85.py)按频道做三次五折划分，每次只用其余折选择整条和窗口门槛。完整开发集[门槛](results/cuts85.json)另存，供后续实验冻结使用。

在同一个工作目录准备 V29、V76 的缓存，按版本号从高到低将前置实验目录加入 `PYTHONPATH`，`X85` 指向本目录，`X16` 指向 V16。创建空的 `models` 与 `results` 子目录，使用安装了 MLX、PyTorch、Transformers 和 scikit-learn 的环境。重做编码需要支持 MLX 的设备。

```sh
python "$X85/asset85.py"
python "$X85/proof85.py"
python "$X85/encode85.py" valid strong --precision full --batch 2
python "$X85/probe85.py" small af
python "$X85/grade85.py"
python "$X16/paired16.py" "$X85"
```

[逐窗变化](results/paired.json)和[按频道重抽样区间](results/intervals85.json)可结合 V16 和 V60 离线复核。此处没有给原目标或额外保留集重新打分。
