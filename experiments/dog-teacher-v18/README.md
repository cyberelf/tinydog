# V18 同一声源的重复和边界

一段录音中的几次吠叫可能音色接近。先找出间隔足够远、前后变化也相似的片段，再看较清楚的一声能否帮助找回较轻的一声。犬声开发集上，有限度地扩展边界找回 3 个窗口，多报 1 个。家庭开发集用同一规则，判断没有变化。

|开发集与处理方法|精确率|召回率|命中窗|误报窗|漏报窗|
|---|---:|---:|---:|---:|---:|
|犬声，V14 对照|93.95%|94.05%|854|55|54|
|犬声，只扩展已确认的发声边界|93.87%|94.38%|857|56|51|
|家庭，V14 对照或使用相同边界规则|86.65%|86.96%|740|114|111|
|家庭，加入重复匹配和移动编码器|86.72%|86.72%|738|113|113|

[分组统计](results/bouts18.json)把相隔不超过 0.45 秒的标注归到同一段。587 条家庭录音中，有 36 条至少含三段犬声，它们贡献了 74 个漏报窗，共漏 111 窗。它们含有的正例也多。按段数分组仅用于查错，推理用不到标注。

[重复匹配](repeat18.py)分别比较频谱、预训练声学特征和两者的组合，要求匹配沿时间连续。以 40 毫秒为一步，不跨录音搜索。[边界复查](switch18.py)对主模型和复查模型都只找到一个报警区间，且主模型最高分超过或等于设定值的录音，才允许复查模型补回紧邻原报警的窗口。这样做无法补救整段漏报。另一个实验增加 [EfficientSED 的 ONNX 导出](https://huggingface.co/Abhinavbilla/efficientsed-fmn10-tf256-onnx)，上表最后一行对应 `w18_paired`。移动编码器参与离线实验，整个组合仍不能直接在 ESP32 上运行。

## 复算与训练

在版本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。用 [V14](../dog-teacher-v14/) 的原始匿名行和 [V18 的改动](results/paired.json)核对逐窗结果。V18 的所有比较仍使用开发集。

在 [V17](../dog-teacher-v17/) 的工作区前置 V18 目录到 `PYTHONPATH`。`E` 表示 V18 训练副本的绝对路径，使用 V15 依赖和 Bash。使用空的训练输出目录，保留原始对照文件。先准备 V14 的分组和校准分数、V15 的时间特征代码和 V11 的声学缓存。

```sh
mkdir -p "$E"/{models,results}
python "$E/assets18.py"
python "$E/bursts18.py"
p=(valid strong cal room weak animal extra)
python "$E/efficient18.py" "${p[@]}"
python "$E/repeat18.py" "${p[@]}"
for branch in b w
do
  if [ "$branch" = b ]; then tag=voice; split=valid; else tag=home; split=cal; fi
  prefix=${branch}18
  rep=("${prefix}_rpt" "${prefix}_match" "${prefix}_chain")
  mob=("${prefix}_eff" "${prefix}_mobile" "${prefix}_paired" "${prefix}_inside")
  python "$E/fit18.py" "${rep[@]}" "${mob[@]}"
  python "$E/check18.py" "repeated${tag}18" "$split" "${rep[@]}"
  python "$E/check18.py" "mobile${tag}18" "$split" "${mob[@]}"
  python "$E/switch18.py" "switch${tag}18" "$split" "${prefix}_chain"
done
python "$E/record18.py"
```

[犬声边界](results/switchvoice18.json)和[家庭边界](results/switchhome18.json)取 `confirmed`，移动编码器取[家庭对照](results/mobilehome18.json)的 `w18_paired`。窗口长度一秒、步长半秒，原标注有任何正时长交集均算正例。
