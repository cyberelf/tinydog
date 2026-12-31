# V27 把犬声从人声和背景声里分出来

在 48 条训练合成录音中，犬声比背景低 6 dB 时，分离声源能让更多犬声被检出。在真实家庭录音上，直接取八条分离声轨中最高的犬声分数会大幅增加误报。能把声音分开，不等于能判断它来自哪种动物。

## 先看分离本身

从 [V24](../dog-teacher-v24/) 的训练素材中取清楚的犬声，分别放入 48 段有人声的训练背景中。重复合成三种信噪比。只用 YAMNet 分数挑一条声轨，干净的原声只用于事后衡量分离效果。−6 dB 这一档，48 次中 39 次提高了尺度不变信号失真比，提升中位数约 15.1 dB。犬声分数达到 0.5 的例数从 5 增至 31。这批[合成对照](results/trial27.json)没有纯负例，不能由此估计精确率。

同样的 0.5 分界放到带原始时间标注的家庭开发集上，单用原声命中 236 窗，误报 24 窗。改用分离声轨的最高分，命中 401 窗，误报 762 窗。对原声中人声分数至少 0.5 的 3,466 窗，命中从 0 增到 56，也多了 265 个误报。这一段只比较未经训练的简单规则。[家庭分数](results/cal_raw27.json)和[犬声分数](results/valid_raw27.json)可独立核对。

## 和已有分类器一起训练

分别输入原声、分离声轨、软加权的重组声音和移除候选声轨后的剩余声音。把犬声、猫声、人声和相对音量汇总成特征，再训练分类器。排列声轨后重算，检查特征不依赖声轨编号。窗口长一秒，步长半秒，与任一原始目标片段有正时长交集即为阳性。

下表按命中、误报、漏报列出分组折外结果。`normal` 在原分类器上增加原声分数和声学统计。`full` 继续加入分离结果。犬声数据有 200 条录音、1,903 窗，按频道分折。家庭数据有 587 条录音、11,093 窗，按录音关联组分折。

|分支与训练范围|原特征|加原声|再加分离|
|---|---:|---:|---:|
|犬声，LightGBM|842 / 70 / 66|844 / 75 / 64|846 / 70 / 62|
|犬声，CatBoost|837 / 74 / 71|838 / 73 / 70|846 / 66 / 62|
|家庭，只用 room，LightGBM|722 / 136 / 129|723 / 132 / 128|720 / 131 / 131|
|家庭，扩充训练，LightGBM|739 / 113 / 112|735 / 119 / 116|737 / 118 / 114|
|家庭，扩充训练，CatBoost|737 / 118 / 114|738 / 111 / 113|732 / 115 / 119|

犬声开发集上，CatBoost 与只加原声相比多找回 8 窗、少误报 7 窗。按频道重抽样，逐窗 F1 提高 0.83 个百分点，95% 区间为 +0.26 到 +1.38。家庭扩充训练的同一对照反而少命中 6 窗、多误报 4 窗。该区间没有校正多次选型的影响。

再把 CatBoost 的分数交给原来的组合模型，犬声分支命中 857 窗，误报 55 窗，漏报 51 窗。比原组合多误报 1 窗。家庭分支命中 738 窗，误报 115 窗，漏报 113 窗，比原组合多误报 1 窗、多漏报 2 窗。单个分类器上的进步没有转化为整套系统的改进。

[犬声结果](results/voice27.json) · [家庭小训练集](results/limited27.json) · [家庭扩充训练集](results/home27.json) · [人声明显的窗口](results/home27_voices.json) · [按录音组重抽样](results/intervals27.json)

## 复算和训练

运行 `python3 ../dog-teacher-v16/paired16.py .`，核对匿名的折外判定。重训接续 [V26](../dog-teacher-v26/) 的训练工作区，需保留 V24 的候选声音、V8 的 YAMNet 和前面各版模型的分数。`X27` 和 `A` 是 V27 空输出训练副本与 V8 的绝对路径。将 `X27` 加到 `PYTHONPATH` 最前，在已有 `cache10` 的工作目录用 Bash 运行。

[Google 的 MixIT 模型](https://github.com/google-research/sound-separation/blob/master/models/neurips2020_mixit/README.md)来自 YFCC100M 训练检查点。下载脚本锁定了文件代次、大小和校验值。单独的 Python 3.11 环境只用于读取官方 TensorFlow 图和生成数值对照。主环境使用 PyTorch 和 Apple Silicon 上的 MLX。三个合成输入上，[CPU](results/verify27_cpu.json)、[MPS](results/verify27_mps.json) 和 [MLX](results/verify27_mlx.json) 与原实现的相对误差均小于 0.003%。分离模型在上游接触过哪些具体录音仍无法完全核实。

```sh
mkdir -p "$X27"/{models,results}
python "$X27/assets27.py"
python3.11 -m venv tf27
tf27/bin/python -m pip install tensorflow==2.18.1 numpy==1.26.4 requests
tf27/bin/python "$X27/reference27.py" inspect
tf27/bin/python "$X27/reference27.py" test
python "$X27/model27.py" --device cpu
python "$X27/model27.py" --device mps
python "$X27/metal27.py"
python "$X27/trial27.py" --device mlx --v8 "$A"
python "$X27/streams27.py" --device mlx --tagger mps --v8 "$A" valid strong cal room weak animal extra
python "$X27/views27.py" valid
python "$X27/views27.py" cal
python "$X27/trees27.py" b27_{raw,stems,normal,full,addon,normal_cat,full_cat}
python "$X27/trees27.py" w27room_{raw,stems,ref,normal,addon,full}
python "$X27/trees27.py" w27_{raw,stems,normal,addon,full,normal_cat,full_cat}
python "$X27/check27.py" voice27 limited27 home27 record
```

`model27.py --device cpu` 检查通过后会写出本地推理所需的参数。没有 Apple GPU 时可省略 MPS 和 MLX 核对，用 `cpu` 处理两步音频计算，浮点差异可能改变个别判断。分离声轨只用于即时计算，仓库不分发录音和模型。未用历史测试集选模型。
