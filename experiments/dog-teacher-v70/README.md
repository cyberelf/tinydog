# V70 用另一套家庭声音检测器定位犬声

增加 [Audio-WestlakeU 的 ATST-SED](https://github.com/Audio-WestlakeU/ATST-SED/tree/3cc3ccfd57b5808d34ad9ef2e89d562f9c220ff9) 后，犬声开发集的单个分类器少误报 4 窗、少漏 3 窗，接入完整系统后没有保留这项优势。家庭开发集的扩充训练版本反而增加了错误。

|开发集逐窗命中 / 误报 / 漏报|犬声|家庭，扩充训练|
|---|---:|---:|
|V24 单模型对照|842 / 70 / 66|739 / 113 / 112|
|单模型加十类环境声 `plus`|845 / 66 / 63|736 / 123 / 115|
|原组合|857 / 54 / 51|740 / 114 / 111|
|原组合加 `plus`|857 / 56 / 51|737 / 112 / 114|
|原组合加前后文 `combined`|857 / 54 / 51|739 / 113 / 112|
|两种都加 `joint`|856 / 54 / 52|737 / 113 / 114|

[犬声](results/b70.json) · [家庭小训练集](results/w70.json) · [家庭扩充训练集](results/w70more.json) · [分组区间](results/intervals70.json)

单模型加十类环境声后，犬声 F1 增加 0.38 个百分点，按频道重抽样的 95% 区间为 −0.15 到 +1.21。家庭 F1 下降 0.71 个百分点，按录音关联组重抽样的区间为 −1.26 到 −0.20。完整组合 `joint` 的两项区间都包含零。这里用相同的训练来源、V24 的三组树模型参数及分组折外评估。家庭另有一批只有整段标签的录音用于整段校准。

## 数据流

[下载程序](assets70.py)固定官方第二阶段 `stage_2_wo_external.ckpt`，按大小和 SHA-256 验证。“无外部数据”是上游对这一阶段的命名，不保证预训练过程没见过某条音频。上游代码采用 MIT 许可。仓库不分发权重或录音。

[独立实现](atst70.py)读出卷积、ATST、双向循环层和十类输出。[校验程序](proof70.py)将官方网络严格加载为完整教师状态，在三条合成信号上逐层比较。帧概率最大绝对误差在 CPU 上约 0.00000203，在 Apple MPS 上约 0.00000102。[数值校验](results/parity70.json)

每个十秒音频块输出 156 帧。按原始时间轴分配一秒窗，分别试验帧均值、峰值、分位数、平滑、声音类别之间的关系和相邻窗变化。单看犬声帧峰值，[犬声开发集](results/valid_ranking70.json)的平均精度 AP 为 87.54%，[家庭开发集](results/cal_ranking70.json)为 88.66%。AP 衡量排序，表中的报警指标使用校准后的判定。

## 复算与训练

在本目录执行 `python3 ../dog-teacher-v16/paired16.py .` 可核对逐窗决定。训练准备 V24 的基线与 V64 的时间映射代码，把本版训练副本 `X70` 加入 `PYTHONPATH`。`ATST_ROOT` 为上文指定的上游版本，只有官方对照步骤需要它及其 Python 依赖。已有权重时可省去下载。

```sh
mkdir -p "$X70"/{models,results}
python "$X70/assets70.py"
PYTHONPATH="$ATST_ROOT:$PYTHONPATH" python "$X70/proof70.py" --root "$ATST_ROOT" --devices cpu mps
python "$X70/encode70.py" valid cal strong room weak animal extra --device mps --batch 6
python "$X70/domestic70.py" valid cal
python "$X70/fit70.py" b70 w70 w70more record
```
