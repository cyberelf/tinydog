# V26 用只有整段标签的家庭录音训练

新增家庭录音没有稳定提高逐窗表现。下面是单个模型在家庭开发集上的折外计数。每种训练方法都和自己的对照比较，阈值由其他折确定。计分仍用同一批 587 段、11,093 窗，其中 851 窗与参考犬声有正时长的交集。

|模型与新增训练方式|命中|误报|漏报|精确率|召回率|
|---|---:|---:|---:|---:|---:|
|CatBoost，V19 含玩耍录音的对照|742|111|109|86.99%|87.19%|
|CatBoost，只补充较可信的负窗口|744|113|107|86.81%|87.43%|
|LightGBM，V24 真实录音对照|739|113|112|86.74%|86.84%|
|LightGBM，加入旧模型给出的概率|740|122|111|85.85%|86.96%|
|时序网络，有时间标注的对照|733|129|118|85.03%|86.13%|
|时序网络，加整段标签|717|138|134|83.86%|84.25%|
|时序网络，加旧模型给出的概率|722|128|129|84.94%|84.84%|
|时序网络，两种信号都加|719|141|132|83.60%|84.49%|

各方案与 V14 组合的结果见 [CatBoost](results/cat26.json)、[LightGBM](results/lgb26.json) 和[时序网络](results/bag26.json)的 `oof`。单模型结果在 `single`。另有[按录音关联组重抽样的区间](results/intervals26.json)。没有重测历史集。

## 只有整段标签时怎么知道犬声在哪

[按录音查重](../dog-teacher-v14/AUDIT.md)后，2,135 条训练录音保留 2,116 条，522 条具有犬声标签。它们属于 `domestic`，不和用于校准的 `weak` 混用。

1. 取四个从未使用这批标签拟合的旧模型，分别对每个窗口打分。[比较整段标签](results/anchors26.json)时，先平均四个原始分数，再看该录音有没有窗口超过零。522 条阳性中有 40 条未触发。训练树模型时分别试验只补入负例、补入二值判定、按置信度加权和保留软概率。新增窗口的基础权重设为 0.46。
2. [时序网络](bags26.py)在每个 100 毫秒位置解码 0.1 秒、0.5 秒和 1 秒区间。带时间标注的录音直接学习区间是否有犬声。只有整段标签的录音每隔半秒取一个一秒区间，用平滑最大值聚合成一个分数，每条录音计算一次分类损失。加入软概率时，对不可靠的时间位置降低权重。
3. [标签检查](proof26.py)核实 35 条低置信阳性没有逐窗监督，在使用整段损失的方案中仍保留整段标签。另核对末尾填充位置的梯度为零，以及手算的两窗聚合值与实现一致。详见[检查输出](results/proof26.json)。

## 复核与训练

在本目录运行 `python3 ../dog-teacher-v16/paired16.py .`，只需标准库即可复算匿名决策。重新训练接续 [V25](../dog-teacher-v25/) 工作区，使用 [V14 家庭训练源](../dog-teacher-v14/REPRODUCE.md)。`S`、`A`、`E` 和 `X25` 指向 V11、V8、V18 和 V25，`X26` 指向独立训练副本并置于 `PYTHONPATH` 最前。使用 Bash 运行以下命令，保留原先查重掩码和训练顺序。

```sh
mkdir -p "$X26"/{models,results}
python "$S/encode11.py" domestic --v8 "$A" --device mps --assets models
python -c 'from apply11 import features; features("domestic",["basic","compact","additional"])'
python "$E/efficient18.py" domestic
python "$E/repeat18.py" domestic
python "$X25/cells25.py" domestic
python "$X26/partial26.py"
python "$X26/proof26.py"
python "$X26/graft26.py" w26_lgb_{negative,hard,confidence,soft} w26_cat_{confidence,negative,hard}
python "$X26/bags26.py" base file both distill --device cpu
python "$X26/check26.py" lgb26 cat26 bag26 record
```
