# V32 重训家庭声音模型的循环层

同一份录音先经过 [CP-JKU 的 BEATs 家庭声音模型](https://github.com/CPJKU/cpjku_dcase24)。在双向 GRU 前取出 156 个时间点的输入，保留前面的编码器，比较冻结循环层、从原权重开始训练和从随机值重新训练。训练两个随机种子，每个 12 轮。

|各方案单独使用，命中 / 误报 / 漏报|冻结循环层|微调循环层|改用平均池化再微调|从随机值重训循环层|
|---|---:|---:|---:|---:|
|[犬声](results/voice32.json)|809 / 106 / 99|826 / 90 / 82|832 / 79 / 76|839 / 78 / 69|
|[家庭，小训练集](results/home32.json)|691 / 144 / 160|697 / 156 / 154|691 / 167 / 160|696 / 159 / 155|
|[家庭，扩充训练集](results/more32.json)|701 / 152 / 150|709 / 147 / 142|702 / 151 / 149|704 / 165 / 147|

另两种方法将最近位置和平均池化的表示一起送入模型，随机遮掉短时段，其中一种降低了容易样本的损失权重。把六种分数都加入原有组合，犬声从 857 / 54 / 51 变为 855 / 56 / 53，扩充训练的家庭分支从 740 / 114 / 111 变为 736 / 113 / 115。[配对重抽样](results/intervals32.json)

## 如何对齐

按原录音时间计算每格活动，训练的一秒窗每 0.25 秒取一个，评分只保留每 0.5 秒开始的窗。跨块时，以窗口中点决定归属，检查最终每个窗口恰好出现一次。核对提取的循环层输入时，复用原循环层和原分类器，测试信号上复现原模型输出。

## 复算和训练

本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。训练需具备 V6 专家权重、V14 查重结果和 V20 的评分依赖。将本版训练副本 `X32` 置于 `PYTHONPATH` 开头，在工作目录中执行以下命令。

```sh
mkdir -p "$X32"/{results,models}
python "$X32/taps32.py" --device mps --batch 6 valid strong cal room weak animal extra
python "$X32/clock32.py" valid strong cal room weak animal extra
python "$X32/train32.py" b32 --modes near fixed pool both cold focus
python "$X32/train32.py" w32
python "$X32/train32.py" w32more
python "$X32/check32.py" voice32 home32 more32 record
```
