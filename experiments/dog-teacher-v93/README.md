# V93 每 40 毫秒提取声音特征

使用 [PE-A-Frame Large 固定版本](https://huggingface.co/facebook/pe-a-frame-large/tree/d7fd29e06effc0fe5630de3b6e4ca784876a1a16)和 [Transformers 参考接口](https://huggingface.co/docs/transformers/model_doc/pe_audio)。这里只验证提取代码。40 毫秒代表特征间隔。模型的注意力能看到同一条录音后面的声音，不能用这个间隔宣称报警只需 40 毫秒。

1. 从 16 kHz 单声道重采样至 48 kHz。末尾不足 40 毫秒时反射补齐，声学卷积全精度计算。长输入每次处理 200 帧，左右各增加最多 12 帧上下文，再取中间有效的输出。
2. 每条录音单独送入 Transformer。保留每秒 25 帧的 1,024 维声音表示和 [94 句文字](prompts93.py)的匹配分。另将第 7、14、21、28 层按时间重叠长度汇总至每 100 毫秒一组。
3. 参考实现与本地 [MLX 实现](audio93.py)分别计算四条合成波形，覆盖短片段、非整帧长度和 10 秒录音。逐层对比相对误差，另查提示词分数的平均与最大绝对误差。全精度、混合精度都在预定容差内。实际使用混合精度，最大相对误差约 0.00050，最大分数偏差约 0.00528。[参考结果](results/ref93.json) · [完整对比](results/proof93.json)

## 复核与使用

`python3 check93.py` 用标准库检查八组数值与资产摘要。重做特征时，先按项目约定配置 V11、V16 等前置版本和 `PYTHONPATH`。在工作目录准备 `models`、`results` 等目录。[单独参考环境](requirements.txt)只用于检验模型和提取提示词。其他实验继续用原来的依赖。将 `PYREF` 指向参考环境的 Python。

```sh
python "$X93/asset93.py" --workers 6
HF_HUB_OFFLINE=1 "$PYREF" "$X93/test93.py"
HF_HUB_OFFLINE=1 "$PYREF" "$X93/reference93.py"
python "$X93/proof93.py"
python "$X93/encode93.py" valid strong cal anonymous72 room weak
```

原始模型约 5.83 GB。录音、中间特征、模型参数和文字向量不包含在公开仓库。无法排除预训练材料与项目音频存在重合。本实验属于离线教师模型研究。
