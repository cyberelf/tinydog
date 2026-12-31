# V25 每 100 毫秒估计发声状态，再推算一秒内是否有犬声

精细建模发声的起止时间，没有减少边界附近的漏报。家庭开发集有 241 个正例窗口与标注重叠不超过 350 毫秒，原系统漏掉 63 个。加入两种状态模型后漏掉 66 个。共有 851 个正例窗口，仍按原始标注计分，不放宽时间容差。

|开发集与模型组合|短重叠漏报|较长重叠漏报|误报总数|
|---|---:|---:|---:|
|家庭，V14|63|48|114|
|家庭，加两种状态模型，用 room 训练|66|48|114|
|家庭，加两种状态模型，用 room、animal 和 extra 训练|66|50|112|
|犬声，V20|38|13|54|
|犬声，加两种状态模型，用 strong 训练|39|16|57|

每行均在同一分支的折外开发录音上计数。家庭、犬声分别有 11,093、1,903 个一秒窗。短重叠也可能来自长叫声的开头或末尾。参见[家庭错误分解](results/home25_durations.json)、[扩大训练集](results/more25_durations.json)、[犬声错误分解](results/voice25_durations.json)和[配对区间](results/intervals25.json)。未重测历史测试集。

## 怎样核对跨窗的叫声

[生成标签](cells25.py)时对每个时刻分别计算 0.1、0.5、1 秒三种区间与人工标注的交集。一个窗口只要有正时长的交集就记为犬声。逐项检查短区间的并集能否还原长区间标签，再核对半秒步长的一秒窗与既有计分程序完全一致。

[时序网络](model25.py)读取整条录音，用同一组声学特征和时序模块比较三种训练目标。

- 直接输出各区间是否有声，作为同结构对照。
- 预测从安静到发声、从发声到安静的条件概率，递推未来区间全为安静的概率。
- 用二状态线性链条件随机场联合处理前后信息，计算指定区间全部安静的概率。区间内有犬声的概率为一减去该值。

这项实验受[Schmid 等人的发声边界研究](https://arxiv.org/abs/2601.04178)启发。两种状态推断均在本项目独立实现。[数值核对](proof25.py)枚举短序列上的全部状态路径，比较[快速算法](lattice25.py)与直接求和的概率和梯度。每种方法核对 77 个查询。[CPU](results/proof25_cpu.json) 和 [Apple GPU](results/proof25_mps.json) 的单精度误差均小于 0.000001。该测试只检验计算实现。

## 复算与训练

在本目录执行 `python3 ../dog-teacher-v16/paired16.py .` 复核折外判定。训练接续 [V24](../dog-teacher-v24/) 工作区，准备 V17 和 V18 特征，`X25` 指向独立训练副本，前置到 `PYTHONPATH`。命令使用 Bash，三个随机种子均训练 22 轮，用最后一轮的模型。训练日志中的单轮阈值是诊断值。表格使用在其余折选择的阈值。

```sh
mkdir -p "$X25"/{models,results}
python "$X25/proof25.py"
python "$X25/proof25.py" --device mps
python "$X25/cells25.py" valid strong cal room weak animal extra
python "$X25/train25.py" b25_{crf,hazard,direct} --device mps
python "$X25/train25.py" w25_{hazard,crf,direct} w25more_{crf,hazard,direct} --device cpu
for part in valid cal more
do
    python "$X25/check25.py" "$part"
done
python "$X25/analyze25.py" voice25 home25 more25
python "$X25/check25.py" record
```
