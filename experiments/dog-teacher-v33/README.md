# V33 让网络估计窗口离犬声边界有多远

家庭开发集 225 个误报和漏报中，30 个窗离判断翻转的边界不超过 100 毫秒。犬声开发集 105 个错误中有 17 个属于这种情况。就算能把这些窗口全改对，其他窗口仍然需要改进。

对一秒窗口的中点 t 和一段标注 [a, b]，取 `0.5 + min(t − a, b − t)`，再在这条录音的所有标注中取最大值。它大于零时窗口和标注有正时长的重叠。等于零表示刚好接触，仍按阴性计。程序用原始标签逐窗核验这个关系。[家庭分布](results/cal_base33.json) · [犬声分布](results/valid_base33.json)

## 训练时多预测一个距离

|分支，命中 / 误报 / 漏报|直接二分类|加距离损失|距边界 100 毫秒内的错误数变化|
|---|---:|---:|---:|
|[犬声](results/voice33.json)|832 / 75 / 76|833 / 75 / 75|24 → 24|
|[家庭，room](results/home33.json)|721 / 140 / 130|730 / 138 / 121|31 → 31|
|[家庭，扩充训练](results/more33.json)|731 / 128 / 120|734 / 128 / 117|27 → 28|

家庭小训练集上单个模型少漏 9 窗、少误报 2 窗。100 毫秒范围内少漏 1 窗，同时多误报 1 窗，净改善来自其他窗口。接入原来的家庭组合后，两个训练范围的距离模型都得到 738 / 114 / 113，原组合是 740 / 114 / 111。

另外比较距离分布、时间不确定性和边缘加权。参考 [DCASE 事件标注约定](https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments)，用只在训练阶段处理短事件的两个对照，分别把短于 250 毫秒的标注延长，或从一秒辅助对照中去掉。合并间隔小于 150 毫秒的事件不改变原一秒窗结果。评分始终使用未调整的时间标签。[分组重抽样](results/intervals33.json)

## 开发分区更正

初次试跑的两项犬声实验沿用了旧版本的分支名称，分派到了家庭开发集。发现后隔离了这两次输出，改为依据训练来源分派，并重新训练了整组犬声模型。这里保留的是更正后的结果。没有用历史测试标签调参。

## 复算与训练

本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。沿用 [V31](../dog-teacher-v31/) 的时间特征及分组，令 `X33` 指向本版空输出副本并加到 `PYTHONPATH`。以下命令在缓存工作目录执行。

```sh
mkdir -p "$X33"/{models,results}
python "$X33/field33.py" strong room animal extra cal valid
python "$X33/bands33.py" baseline
for branch in b33 w33 w33more
do
    python "$X33/train33.py" "$branch"
done
python "$X33/bands33.py" voice33 home33 more33 record
```
