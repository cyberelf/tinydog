# V90 补充不同物种的叫声和容易混淆的家庭声

只从 [FSD50K 官方开发包](https://zenodo.org/records/4060432) 中的训练部分选取录音。初选 1,512 条，共 3 小时 16 分 12 秒。与既有 20 个分区比较后排除 25 条，内部去重另排除 9 条。余下 **1,478 条**来自 547 个上传者，其中犬声 373 条、猫声 198 条、人呼吸和叹息 153 条。该数据只有整条标签，不能据此推断犬吠的起止时刻。

## 选择和核对

- [选择程序](choose90.py)按固定散列顺序抽样，限制每类和每位上传者的数量。排除明显含音乐的描述、猫狗同标签和疑似含犬声的负例。过滤依赖原始元数据，仍可能有遗漏。
- [录音来源](https://huggingface.co/datasets/Fhrozen/FSD50k/tree/ccf1acaff12f3f4a4c10052dddafbb6d22152c9b/clips/dev)固定到同一版本。[原始 ZIP 目录](inventory90.py)提供 40,966 条记录。逐条核对字节数和 CRC32，另记本地文件的 SHA-256。最初用时长上限拦住的两条长录音通过同一核验后保留。[总量](results/audio90.json)不含录音路径。
- 使用 [V14](../dog-teacher-v14/AUDIT.md) 的声学片段匹配。命中大范围匹配或绝对相关系数达到 0.90 的候选，只从新训练集移除。仍可能漏掉时间很短或经过变速处理的重复。[排除汇总](results/audit90.json)
- 初选录音分别采用 CC0、CC BY 3.0 和 CC BY-NC 3.0，具体见[分布](results/selection90.json)及原始逐条许可。仅用于本地研究，不发布音频、个人资料或权重。

## 复核

本目录执行 `python3 check90.py` 可核对离线汇总。准备好 V14 的训练环境和重合筛查缓存，按实验目录将源码加入 `PYTHONPATH`，在工作目录执行以下命令。最后两条供 V91 与 V92 提取训练输入。

```sh
python "$X90/fsd90.py"
python "$X90/choose90.py"
python "$X90/inventory90.py"
python "$X90/fetch90.py" --workers 5
python "$X90/audit90.py" prepare audit
python "$X23/rhythm23.py" sounds90
python "$X90/encode90.py" yam ced bio wide --v8 "$A"
```
