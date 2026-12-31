# V13 复核和训练

## 从公开记录复算

在仓库根目录运行下列命令。需要 Python 3.11 或更高版本。无需联网、下载音频或安装第三方库。

```sh
python3 experiments/dog-teacher-v13/replay13.py
python3 tools/check.py
```

脚本校验模型规则、代码和三份匿名判定表，逐行重算命中、误报、漏检。若本地有相应权重还会检查其摘要。缺少权重时，这一步只能核对记录。折外表是各折单独训练和校准后的决策，全量重拟合的交付模型在开发录音上可能给出不同分数。

## 对新音频推理

需要拥有与 [frozen.json](frozen.json) 匹配的训练产物，包括 V6、V8、V10 至 V13 的相关文件。目录名保持为相邻的 dog-teacher-vN。仓库没有分发这些权重或原始录音。准备好 [V12 的基础模型和资源](../dog-teacher-v12/REPRODUCE.md) 以及 V13 的资源后，可运行下列命令。将资源合并放到同一目录，并给临时文件留足空间。

```sh
python3 experiments/dog-teacher-v13/infer13.py sample.wav --assets "$ASSETS" --branch room13 vocal13
```

输出给出窗口起止时间、离分类阈值的距离和二值判定。分数大于等于零就报犬声。分数没有校准为概率。默认用 CPU，也支持 Apple MPS。家庭录音用 room13，主要关心犬类发声时用 vocal13。分支按用途选择。

## 从原始数据训练

需要恢复各版相同的分区、数据次序及上游模型。音频来源会失效，部分历史模型文件需要另行准备。以下步骤记录这次实验的依赖和先后顺序，不能保证重新训练后权重的每个字节都相同。

1. 在独立工作副本中保留原始归档，把 V13 的 results 移至 recipes，建立空的 results 和 models，另存原 frozen.json。旧版代码及运行产物保持不变。按 [V12 说明](../dog-teacher-v12/REPRODUCE.md) 准备输入、分区与开发集的模型输出。设置 PYTHONPATH，依次加入 V13、V12、V11、V8、V6、V10 目录。下面用 Q、D、S 分别指向 V13、V12、V11 的绝对路径，在同一个含 cache10 目录的工作区运行。
2. 按 [requirements.txt](requirements.txt) 准备 Python 3.11 环境。使用 assets13.py 下载固定版本的 [Melati EAT](https://huggingface.co/Scicom-intl/Melati-AudioSet-EAT-Large)、[AVES2](https://huggingface.co/EarthSpeciesProject/esp-aves2-sl-beats-all) 和 [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)。遵守各资源自己的许可。训练脚本从工作区 models 读取部分编码器。
3. 用 V12 的 distractors12.py 和这里的 background13.py 准备新增训练音频。依赖 [AudioSet Strong](https://research.google.com/audioset/download_strong.html) 的训练标注、原始来源清单和各分区音频摘要。background13.py 检查清单、视频来源和整段音频。开发数据的标签只在开发步骤使用。

```sh
python "$Q/assets13.py" --assets models
python "$D/distractors12.py" --audio
python "$Q/background13.py"
python "$S/encode11.py" background --assets models --device mps
python "$D/prep12.py" background
python "$Q/uncertain13.py" strong room animal extra background
python "$Q/filtered13.py" room strong valid cal weak --assets models --device mps
parts="room strong animal extra background cal valid weak animaldev"
python "$Q/eat13.py" $parts --assets models --device mps
python "$Q/eatgrid13.py" $parts
python "$Q/animal13.py" $parts --assets models --device mps
```

以上使用 Bash 的分词规则。下列 Python 片段从工作副本的 recipes 取出实际参数，包括训练时使用的 MPS 设备。改用 CPU 可替换对应的设备设置。模型需要先完成上游训练和特征提取，模型名称本身无法恢复参数。

```python
import json
from pathlib import Path

import adapt13
import learn13
import probe13

for file in sorted((learn13.ROOT / "recipes").glob("*.json")):
    key = file.stem
    if not key.startswith(("a13_", "sv13_", "s13_", "w13_", "b13_", "v13_")):
        continue
    cfg = json.loads(file.read_text())["cfg"]
    if key.startswith("a13_"):
        adapt13.fit(cfg)
        if key == "a13_home":
            adapt13.apply("weak", key, cfg["device"])
    elif key.startswith("sv13_"):
        probe13.train(key, cfg["parts"], cfg["cols"], cfg["target"])
    else:
        learn13.train(cfg)
```

最后计算开发集折外结果并生成新的锁定文件。若最佳组合发生变化，seal13.py 会拒绝沿用原来的选型检查。应当另行记录变更以及对应的开发结果。

```sh
python "$Q/vote13.py" avote13 more devoice negatives adapt aves
python "$Q/voicegate13.py"
python "$Q/factor13.py" round13
python "$Q/factor13.py" wide13 --scene bio clip new extended --local views labels new broad extended
python "$Q/seal13.py"
python "$Q/replay13.py"
```
