# V100 组合短录音、文字和时序证据

把 [V85](../dog-teacher-v85/) 的短录音复核与 V95 文字匹配、V96 补充样本、V98 时序输出进行比较。按犬声频道留出，仍使用一秒窗、半秒步长。只运行了 `initial` 和 `temporal` 两组。依赖 V97 两个完整模型的组合未运行。

[时序组合](results/temporal_metrics100.json)中，`both_trust` 命中 864 窗，误报 49 窗，漏报 44 窗，精确率 94.63%，召回率 95.15%。与 V85 相比，[仅一处判断改变](results/temporal_changes100.json)。每组有 112 个候选或对照，最低错窗数为 93。差距很小且看过开发结果，无法据此认定新数据上也能提高。

[初次组合](results/initial_metrics100.json) · [组合条件](combine100.py)
