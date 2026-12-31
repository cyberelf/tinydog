# V24 增加 94 只狗的声音

用 1,835 段候选犬声和 1,102 条背景录音生成 1,152 条十秒训练录音。新增 21,888 个窗口，其中 6,288 个与插入的目标声音重叠。用真实开发录音检查是否受益。所有结果均按原始逐窗标注计分，历史测试集只参与查重。

|开发录音与组合方案|命中|误报|漏报|
|---|---:|---:|---:|
|犬声，V20|857|54|51|
|犬声，V20 加入合成数据训练的 CatBoost 分数|858|56|50|
|家庭，V14|740|114|111|
|家庭，V14 加入合成数据训练的 CatBoost 分数|740|113|111|

这是 [CatBoost 犬声对照](results/treesvoice24.json) 和 [家庭对照](results/treeshome24.json) 中 `baseline` 和 `24_cb` 的比较。另有相同参数、只用真实数据训练的对照 `19_ref`。这些数字不能单独归因于某个训练样本。另见[配对区间](results/intervals24.json)。

LightGBM 单模型对混合比例比较敏感。对犬声开发集，合成数据权重从 0 增至 0.12 后，误报从 70 降到 67，漏报从 66 降到 62。家庭开发集则从 113 个误报、112 个漏报增至 121 个误报、119 个漏报。注意区分[犬声](results/dosevoice24.json)和[家庭](results/dosehome24.json)文件里的单模型 `single` 与组合 `oof`。

## 如何防止相同的狗或片段跨分区

使用 [Canine Age Transition Vocalization Dataset](https://huggingface.co/datasets/ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset) 的发声序列和元数据。数据按 CC BY-NC-SA 4.0 许可提供，使用者需核对原数据的条款。本仓库仅提供实验代码和汇总结果，未附原音、合成音频或训练权重。没有调用来源相近的监督检测器。

1. 从 55,369 条原始序列中初选 5,064 条。按波形片段与训练、开发和留存数据比对，排除有关联的狗和视频。
2. 放宽到[整库检索](results/family24.json)，比较时长至少 0.32 秒的 52,619 条序列与犬声开发和测试音频。212 条有高相关片段，涉及 13 只狗。另查 2,750 条更短序列，未发现额外关联。
3. [多频段复核](results/support24.json)对其中 104 条提供了较强证据。其余 108 条里，102 条的能量集中在一个尖峰附近，相关性可能由相同频率造成。全部候选关联仍按保守口径排除。短片段检索可能漏检，不据此保证所有来源完全独立。
4. 在筛查后保留的 4,083 条初选序列中，筛出犬声突出、其他声源分数低的片段。用能量包络找起止、保留余量，在独立于评估录音的背景上随机放置，插入信噪比分布见[生成记录](results/mix24.json)。时间是算法估计，不能视为人工精标。该筛选偏向容易辨认的犬声。

## 复算与训练

本目录执行 `python3 ../dog-teacher-v16/paired16.py .`，可从匿名逐窗差异复核结果。完整运行需具备 [V21](../dog-teacher-v21/) 工作区、已下载的训练素材和对应数据访问权，按 [V14](../dog-teacher-v14/) 保留查重输入，准备好 [V19](../dog-teacher-v19/) 的基准。`X` 指向单独的 V24 训练副本，置于 `PYTHONPATH` 最前。`S` 和 `A` 分别指 V11、V8 目录。以下使用 Bash。

```sh
mkdir -p "$X"/{models,results}
python "$X/assets24.py" metadata sequences
python "$X/corpus24.py"
python "$X/screen24.py"
for stage in family brief offset aligned
do
    python "$X/${stage}24.py" --device mps
done
python "$X/support24.py"
python "$X/signal24.py" --v8 "$A" --device mps
python "$X/mix24.py"
python "$S/encode11.py" mix24 --v8 "$A" --device mps --assets models
python -c 'from apply11 import features; features("mix24",["basic","compact","additional"])'
python "$X/fit24.py" {b,w}24_{ref,light,half,solo,both,cb,cbplay}
python "$X/compare24.py" valid dosevoice24
python "$X/compare24.py" cal dosehome24
python "$X/compare24.py" valid treesvoice24 --cat
python "$X/compare24.py" cal treeshome24 --cat
python "$X/record24.py"
```
