# V29 人声编码器能否帮助找到犬声

用同一批声音测试 [Whisper-small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d) 的声音表示。保留编码器第 3、6、9 和 12 层，每 100 毫秒提取特征。没有解码或保存谈话内容。分两种方式利用这些特征，一种是分别训练整段和逐窗的线性分类器，另一种是与已有的声学特征一起训练时序网络。

## 在原组合中加入线性分类器

|开发数据，命中 / 误报 / 漏报|原组合|只加整段|只加逐窗|两者都加|
|---|---:|---:|---:|---:|
|犬声|857 / 54 / 51|857 / 55 / 51|859 / 55 / 49|860 / 55 / 48|
|家庭|740 / 114 / 111|729 / 120 / 122|738 / 114 / 113|729 / 120 / 122|

犬声开发集上两者都加时，精确率 93.99%，召回率 94.71%。在 217 个原声人声分数至少 0.5 的窗口中，命中仍是 70 窗，误报从 12 增至 13。多检出的犬声来自其余窗口。家庭开发集的 3,466 个人声明显窗口，命中从 150 增至 152，误报从 32 增至 33，整批家庭录音的错误反而增加。人声分数来自 YAMNet，非人工逐字标注。

按频道或关联录音重抽样，加入两种分类器相对原组合的 F1 变化，犬声 95% 区间为 −0.23 至 +0.44 个百分点，家庭为 −3.86 至 +0.71 个百分点。[犬声结果](results/voiceprobes29.json) · [家庭结果](results/homeprobes29.json) · [区间](results/intervals29.json)

## 直接训练时序网络

原声学特征和四层人声表示可以直接拼接，也可以让网络利用人声表示调整对原声学特征的权重。另比较人声明显处增加损失权重和单独输入人声表示。以下采用相同训练计划和分折。

|单独的时序网络|原声学特征|只用人声编码器|人声参与调节|
|---|---:|---:|---:|
|[犬声](results/voice29.json)|833 / 75 / 75|833 / 76 / 75|837 / 73 / 71|
|[家庭，room](results/home29.json)|723 / 135 / 128|519 / 340 / 332|707 / 154 / 144|
|[家庭，扩充训练](results/more29.json)|733 / 125 / 118|576 / 279 / 275|711 / 143 / 140|

只使用整段标签的声音没有逐窗监督。所有结果使用原始标签和半秒步长的一秒窗。没有使用历史测试标签选型。

## 复算与训练

本目录运行 `python3 ../dog-teacher-v16/paired16.py .`。重训时沿用 [V27](../dog-teacher-v27/) 的模型分数、查重结果及软硬件环境。令 `X29` 为本版空输出训练副本，加入 `PYTHONPATH`。在已有缓存的工作目录用 Bash 执行以下命令。

```sh
mkdir -p "$X29"/{models,results}
python "$X29/assets29.py"
python "$X29/speech29.py" mlx half mps
python "$X29/encode29.py" valid strong cal room weak animal extra --device mlx --batch 3
python "$X29/probe29.py" valid cal
for branch in b29 w29 w29more
do
    python "$X29/train29.py" "$branch" base fusion condition speechweight speech --device cpu
done
python "$X29/check29.py" voiceprobes29 homeprobes29 voice29 home29 more29 record
```

[数值对照](results/agreement29.json)使用 Transformers 的原始编码器作为参照。MLX 单精度四层最大相对误差约 0.00113%。没有 Apple GPU 可将验证和计算设备换为 `cpu`。推理代码使用固定版本和校验值，预训练录音与评测录音是否完全独立仍无法核实。
