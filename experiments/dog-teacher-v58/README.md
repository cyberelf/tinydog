# V58 按 160 毫秒读出声音和文字的相似度

用 [FineLAP 公开权重](https://huggingface.co/AndreasXi/FineLAP/tree/b419aa22947d29907a5567f21b81bf3b39a40449) 计算声音和文字的局部、整段相似度。按原来的录音分组校准报警线，逐窗评价。所有行均保留一秒窗口和半秒步长。对照使用 [V24](../dog-teacher-v24/) 的真实录音树模型。

|分支，命中 / 误报 / 漏报|原树模型|加文字查询及类别对比|原组合|原组合加入左项|
|---|---:|---:|---:|---:|
|[犬声](results/b58.json)|842 / 70 / 66|842 / 59 / 66|857 / 54 / 51|855 / 55 / 53|
|[家庭，扩充训练集](results/w58more.json)|739 / 113 / 112|731 / 126 / 120|740 / 114 / 111|740 / 116 / 111|

单独看犬声树模型，解决了 17 个误报，新增 6 个。补回 9 个漏报，同时新增 9 个。改善大多来自没有犬声标注的录音，误报从 35 降至 26。与犬声标注重叠不超过 0.35 秒的窗口，漏报从 46 增至 50。[犬声变化](results/valid_errors58.json) · [家庭变化](results/cal_errors58.json) · [较小家庭训练集](results/w58.json)

按组重抽样，增加文字对比后，单模型的犬声 F1 变化约 +0.56 个百分点，95% 区间 −0.24 至 +1.47。家庭 F1 变化约 −1.19 个百分点，区间 −2.46 至 −0.02。[配对区间](results/intervals58.json)

## 对齐和复核

[论文](https://arxiv.org/abs/2604.01155) 使用过 AudioSet Strong 等数据，和本研究部分录音的来源可能重叠。这里冻结了编码器，只在训练分区拟合新的分类器。相似度按 25 毫秒谱窗、10 毫秒帧移及每格 16 帧对齐。汇总均值时计算和一秒窗重合的实际长度，另保留峰值。按两种措辞各生成 48 条查询，其中 Meow 和 Caterwaul 在原清单和补充清单中重复。第一次检查后把 96 个向量中的 4 个重复项去重，模型训练和统计只使用 92 个不同的查询，类别比较按最大值处理。

[编码器数值验证](results/proof58.json)用合成信号分别测试 MLX 单精度和半精度，和 PyTorch 结果的相对误差约为 0.00022% 和 0.28%。[犬声单提示](results/valid_probe58.json)和[家庭单提示](results/cal_probe58.json)列出各声类分数的平均精确率，描述排序表现。

## 复算和训练

本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。训练需具备 V12 分词器、V24 原始对照、V32 对齐缓存和前序组合模型。令 `X58` 指向放在 `PYTHONPATH` 开头的训练副本，在工作目录执行以下命令。程序按 `model58.py` 中的 SHA-256 校验原始权重。

```sh
mkdir -p "$X58"/{results,models} models/fine58
curl -fL "https://huggingface.co/AndreasXi/FineLAP/resolve/b419aa22947d29907a5567f21b81bf3b39a40449/model.safetensors" -o models/fine58/model.safetensors
python "$X58/encode58.py" --check --device half valid strong cal room weak animal extra
python "$X58/contrast58.py" valid cal
python "$X58/probe58.py" valid cal
python "$X58/fit58.py" b58 w58 w58more record
python "$X58/changes58.py" valid cal
```
