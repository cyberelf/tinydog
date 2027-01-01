# V98 在已有特征上对照时序训练

复用 [V97](../dog-teacher-v97/) 的训练和评分程序，把输入换成 V17 和 V18 已有的整段及局部声学表示。比较常规损失、边界加权、对比损失和不同输入范围。保留训练配置、各折校准与开发结果。

[犬声开发](results/voice98_valid_metrics.json)的对照有 96 处错窗。新的单项或组合最低 99 处。[家庭开发](results/home98_cal_metrics.json)中，对照为 740 个命中、109 个误报、111 个漏报。只在低把握处使用多模型均值的 `mean_joint_uncertain` 为 745、108、106。该项从多个开发方案中选出，尚未复测。[整条标注](results/home98_weak_metrics.json)只能评价整条是否含犬声。

[输入与训练](existing98.py) · [评分](grade98.py)
