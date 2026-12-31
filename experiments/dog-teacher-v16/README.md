# V16 音频大模型能否帮忙

直接提问时，模型容易漏掉有犬声的录音。取出声音特征、再用训练录音学习分类，对家庭逐窗结果有小幅帮助。比较的是开发集，尚未达到双 95%。

## 直接问整段有没有犬声

用 [Qwen2.5-Omni-7B 的四位量化版本](https://huggingface.co/giangndm/qwen2.5-omni-7b-mlx-4bit)在本机处理音频，比较肯定和否定两个词的分数。问题包含吠叫、低吼、喘气、呼吸和舔舐，原文见 [broad](omni16.py)。家庭集按录音分组、犬声集按频道分组选择阈值。

|开发集，按整条录音计数|命中|误报|漏报|精确率|召回率|
|---|---:|---:|---:|---:|---:|
|家庭，587 条|62|5|15|92.54%|80.52%|
|犬声，200 条|91|35|24|72.22%|79.13%|

[未校准与折外结果](results/file16.json)分别保留。两组的标签范围不同，尤其是对喘气的处理。直接按模型回答筛除录音会丢掉不少阳性，后续沿用软分数。

## 取出音频特征，再做逐窗判断

取第 12、23 和 32 层的声音表示，每半秒汇总一次，分别训练整段和逐窗分类器。用[相同家庭开发折](results/hometaps16.json)比较相关规则。每窗一秒，步长半秒，保留所有正时长重叠。

|家庭开发集，11,093 个窗口|命中|误报|漏报|精确率|召回率|
|---|---:|---:|---:|---:|---:|
|V14 的原方案|740|114|111|86.65%|86.96%|
|换一套整段过滤规则|737|113|114|86.71%|86.60%|
|该规则再加入三层整段声音特征|741|113|110|86.77%|87.07%|
|V14 原规则同时加入整段和逐窗特征|738|114|113|86.62%|86.72%|

同一过滤规则内，加入特征后净少漏 4 窗。相对 V14 原方案少报 1 窗、少漏 1 窗。在另一个只有整段标签的开发集，两种使用新规则的方案均误报 6 条，原方案误报 5 条。成绩的变化只有一两条录音，无法证明稳定提高。犬声分支的三种[特征组合](results/voicetaps16.json)均未超过原方案。

## 复核和重训

直接运行 `python3 paired16.py`，只用 Python 标准库。它按哈希定位 V14 的匿名折外判断，用[变化清单](results/paired.json)复原每个方案，再与各自结果文件比较。可在后续版本的目录中执行 `python3 ../dog-teacher-v16/paired16.py .`。

训练需先完成 [V15](../dog-teacher-v15/REPRODUCE.md) 的开发集特征和分组工作。保留 V16、V15、V14、V13、V12、V11、V8、V6 和 V10 的 `PYTHONPATH` 顺序。这里使用 Python 3.11 和 Apple Silicon 上的 MLX。`N` 是 V16 训练副本的绝对路径。以下为 Bash 命令，在有 `cache10` 的工作目录执行。使用空训练输出目录，以免复用发布结果。权重下载、录音缓存均留在本机。仓库仅提供程序和匿名结果。

```sh
mkdir -p "$N"/{models,results}
python "$N/assets16.py" config tokenizer model
python "$N/mel16.py"
python "$N/smoke16.py"
python "$N/score16.py" valid cal --questions broad
python "$N/file16.py"
python "$N/check16.py" broad16 broad
python "$N/hidden16.py" valid strong cal room weak
python "$N/probes16.py" v16_a12 v16_a23 v16_a32 b16_a12 b16_a23 b16_a32
python "$N/probes16.py" s16_a12 s16_a23 s16_a32 w16_a12 w16_a23 w16_a32
python "$N/transfer16.py" valid voicetaps16 a12 a23 a32
python "$N/transfer16.py" cal hometaps16 a12 a23 a32
python "$N/record16.py"
```

预训练阶段接触过的全部录音无法核对。复算只验证已记录的折外结果，重训时可能出现数值差异。
