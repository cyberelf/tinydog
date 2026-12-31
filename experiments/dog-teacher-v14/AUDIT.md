# V14 录音查重

同一段声音会出现在不同的文件中。补充训练录音中，听起来相同的两声短叫在两份文件里只偏移了 92 个采样点，约 5.75 毫秒。两段局部波形对齐后的归一化相关系数为 0.963。仅按文件名或整段校验值去重会漏掉这种情况。

|数据用途|原录音数|排除数|保留数|
|---|---:|---:|---:|
|原有训练分区合计|9,417|70|9,347|
|原有开发分区合计|2,440|18|2,422|
|新增真实家庭声音，只有整段标签|2,135|19|2,116|
|新增合成训练声景|2,412|0|2,412|

表中统计各分区可用录音。各模型只使用配方指定的分区。原有训练分区包含补充池，只有经过筛选的部分补充样本参加训练。数字不代表每个模型实际见过的样本量。

## 如何处理

1. [查找候选](marks14.py)以 10 毫秒为步长，取音量峰值和频谱突变附近的 0.8 秒片段，用 24 个频带的变化寻找候选。候选筛选不读取标签或模型分数。
2. [波形核对](shared14.py)在候选附近搜索具体偏移，检查多段活跃声音是否一致。[多频段核对](support14.py)再比较不同频带和压低强窄带声音影响后的相关性。单一持续音可能产生很高的波形相关，不能仅凭相关系数判重。
3. [训练筛查](clean14.py)在训练或校准前排除与保留分区含相似片段的录音。原训练池与开发池之间有匹配时，排除训练侧。补充池内部另外查到 24 段录音、7 组重复，最大一组有 12 段。新听审训练从每组最多取一段可信样本。
4. [分折](groups14.py)把校准数据内剩下的 4 对相似录音分别放到同一折。所有评测录音及原始标注保持不变。

在与原有训练及开发录音比对时，家庭历史集有 24 段通过多频段筛查。加上新增训练录音后，涉及的家庭历史录音为 29 段。训练和校准侧已处理。犬声训练及补充池与犬声开发和历史测试集之间没有检出通过波形核对的片段。筛查只能发现对齐后仍足够相似的声音，无法排除所有变速、变调和重新录制的情况。历史分数仍按当时的训练条件解释。

## 如何复核

在仓库根目录执行 `python3 experiments/dog-teacher-v14/auditcheck14.py`，只需标准库。它检查公开汇总、排除索引、分组和计数的一致性。公开文件不包含评测录音的两两匹配明细。要从波形重新进行筛查，需要按实验顺序还原各分区的 16 kHz PCM 缓存。设置和 V13 相同的依赖及 PYTHONPATH，再把 V14 路径加入搜索路径。下列命令中的 H 指向 V14 目录。

```sh
python "$H/marks14.py"
python "$H/marks14.py" synthetic domestic
for mode in pilot evaluation development internal calibration additional
do
    python "$H/shared14.py" "$mode"
done
python "$H/support14.py" pilot14 eval_duplicates14 dev_duplicates14 internal_duplicates14 calibration_duplicates14 new_duplicates14
python "$H/clean14.py"
python "$H/clean14.py" --extra
python "$H/groups14.py"
python "$H/auditcheck14.py"
```

[训练排除清单](results/clean14.json) · [原数据跨分区统计](results/support_eval_duplicates14.json) · [新增数据跨分区统计](results/support_new_duplicates14.json) · [校准分组](results/fold_groups14.json)
