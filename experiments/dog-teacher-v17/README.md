# V17 同时训练家庭声与犬吠

两个任务共用声音特征，各有自己的输出层。家庭标签包含更宽泛的犬声，犬吠集依照 dog 和 dog_noise 计分。联合训练提升了单个网络的分数，加入原有组合后，两组开发录音都有小幅退步。

|开发录音与方案|精确率|召回率|误报窗|漏报窗|
|---|---:|---:|---:|---:|
|家庭，V14 对照|86.65%|86.96%|114|111|
|家庭，加入联合网络|86.62%|86.72%|114|113|
|家庭，加入十种样本加权模型|86.65%|86.96%|114|111|
|犬声，V14 对照|93.95%|94.05%|55|54|
|犬声，加入联合网络|93.73%|93.83%|57|56|
|犬声，加入单独训练的犬声网络|93.85%|94.05%|56|54|

[逐窗改动](results/paired.json)能解释总数相同的情况。样本加权找回一个家庭漏报，同时漏掉另一窗。联合网络在犬声集改对两窗，又新错六窗。家庭开发集共 587 段、11,093 窗，犬声开发集共 200 段、1,903 窗。都沿用 [V14](../dog-teacher-v14/) 的分组和折外校准，不涉及历史复测集。

[联合网络](network17.py)同时学习 20 毫秒、100 毫秒、半秒、一秒四个尺度，另有语音、猫声和犬声种类等辅助输出。分别对每个单模型用整批开发集选择阈值时，联合模型的犬声 F1 从单独训练的 92.05% 提升到 93.07%，家庭 F1 从 82.82% 提升到 83.90%。训练设备、批大小和总更新次数有差异。以上单模型分数仅用于观察训练，表中用同一折外程序比较组合效果。

弱标注开发集的 1,201 条录音只能按整段计分。加入联合网络后，189 段命中、4 段误报、2 段漏报，误报较对照少一段。这个结果无法说明是否找准了每次发声。

## 复算和训练

标准库复算命令为 `python3 ../dog-teacher-v16/paired16.py .`。命令从 V14 的匿名判断出发，逐个翻转记录中发生变化的判断，再核对误报、漏报、精确率、召回率和 F1。不会重新运行音频。

重训使用 [V15 的工作区](../dog-teacher-v15/REPRODUCE.md)、原始 V14 分组和 V15 的 Python 依赖。把 V17、V16、V15 依次加入后续版本共用的 `PYTHONPATH`，保留 V14、V13、V12、V11、V8、V6、V10 的顺序。V16 在这里仅提供复算程序，无需 MLX。下列命令使用 Bash，`B` 表示 V17 训练副本的绝对路径。在含 `cache10` 的工作目录下运行。为避免旧输出被复用，训练副本的 `models` 和 `results` 应为空，保留已经发布的结果用于比对。

```sh
mkdir -p "$B"/{models,results}
python "$B/strata17.py"
python "$B/data17.py" strong valid cal weak room animal extra
python "$B/fit17.py" joint17 --device mps --bs 48
python "$B/fit17.py" voice17 home17 --device cpu --bs 32
python "$B/voice17.py" jointvalid17 joint17_1703
python "$B/voice17.py" splitvalid17 voice17_1703 joint17_1703
python "$B/test17.py" jointcal17 joint17_1703
python "$B/test17.py" splithome17 home17_1703 joint17_1703
k=(w17_generic w17_speech w17_typed w17_expert w17_inside w17_domain w17_space w17_orig w17_phone w17_related)
python "$B/focus17.py" "${k[@]}"
python "$B/test17.py" focusall17 "${k[@]}"
python "$B/record17.py"
```

可以把 `mps` 换成 `cpu`，重训数值可能略有变化。训练脚本只从训练分区估计均值和方差，按预先设定的三个轮次平均预测。固定组合的分数来自 [家庭](results/jointcal17.json) 的 `timing_conditional_bounded` 和 [犬声](results/splitvalid17.json) 的 `joint17_1703_conditional_soft`。
