# 复核 V114

## 在仓库里复算

从仓库根目录执行 `python3 experiments/dog-teacher-v114/check114.py`。只需要 Python 3.11 或更新版本。它从匿名分组计数重建 54 张混淆表和 30 组分阵结果，检查各流程的分母、门槛、筛选关系和 68 条听审记录。它不能从计数还原音频或独立验证上游训练资料。

逐窗和整条结果每组按 `[TP, FP, FN, TN]` 存储。`groups.json` 有两个门槛，其余四份 `*_groups.json` 各有一种流程。`report.json` 记录主评测和输入摘要。`overlap.json`、`gate.json`、`raw.json`、`isolated.json` 分别对应按作者方式拼接、只保留第一步候选、候选原声交给检测器、分离候选声再检测。分阵结果见 `bouts.json`，`bout_groups.json` 的每行依次是命中、多报、漏报和无犬声标注录音中的多报数。第四项是第二项的子集。

## 重新跑模型

需要单独取得原始数据和权重。以下命令以 Apple Silicon、Python 3.11、PyTorch 2.8 为例。主评测用 MPS，双向 GRU 在 CPU 上计算，分离对照使用 MLX。完整流程需要联网下载数 GB 的公开研究资料，以及一个空的可写工作目录。源数据和权重按各自许可使用。公开档案只保留代码、匿名计数和复核结论。

先在仓库根目录设置工作路径。`WORK` 指向独立的实验目录。`REF` 指向按 [V10](../dog-teacher-v10/REPRODUCE.md) 和 [V11](../dog-teacher-v11/REPRODUCE.md) 生成的 `cache10`，仅用 `strong` 和 `valid`。`strong` 只做声音查重。`valid` 还用于验证能否复现 V12 的两个历史结果。

```sh
E="$PWD/experiments"
D="$E/dog-teacher-v114"
: "${WORK:?set WORK}" "${REF:?set REF}"
mkdir -p "$WORK"
cd "$WORK"
export TMPDIR="$WORK" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$WORK/cache" PIP_CACHE_DIR="$WORK/pip"
export PYTHONPATH="$D"
for v in 69 90 102 19 71 14 12 11 8 6 10 9
do
  PYTHONPATH="$PYTHONPATH:$E/dog-teacher-v$v"
done
python3.11 -m venv env
. env/bin/activate
python -m pip install -r "$E/dog-teacher-v11/requirements.txt" mlx==0.33.0 transformers==4.55.4 tokenizers==0.21.4
mkdir -p cache10/valid cache10/strong
for p in valid strong
do
  cp "$REF/$p/manifest.json" "$REF/$p/pcm.bin" "cache10/$p/"
done
cp "$REF/valid/supervision.json" cache10/valid/
python "$D/test114.py"
```

### 取数与查重

[DataSED](https://zenodo.org/records/15346092) 仅按范围读取所选成员，校验 ZIP 目录、两个标注表和解压校验码。[Cuaya 等人的实验室录音](https://zenodo.org/records/23806945) 按 V19 文件摘要和重采样后的波形摘要核对。[FSD50K](https://zenodo.org/records/4060432) 使用官方评测集。只取标有 Animal 且有上传者的条目，排除音乐标签、V90 音乐相关文字匹配和非 CC0、CC BY 3.0、CC BY-NC 3.0 的条目。原始分母含 901 条，其中 161 条标有 Dog。音频从[固定版本镜像](https://huggingface.co/datasets/Fhrozen/FSD50k/tree/ccf1acaff12f3f4a4c10052dddafbb6d22152c9b/clips/eval)逐条获取，和原发行包核对字节数及 CRC32。

```sh
python "$D/fetch114.py" tables event background --workers 3
python "$E/dog-teacher-v19/files19.py" metadata annotations audio
python "$D/animals114.py"
python "$D/prepare114.py" prepare event play animals background
python "$D/prepare114.py" screen event play animals background
```

查重沿用 [V14](../dog-teacher-v14/shared14.py) 和 [V71](../dog-teacher-v71/screen71.py)。先用频谱特征寻找相似片段，再按波形对齐确认。候选相似度大于 0.84，确认条件为局部归一化互相关绝对值至少 0.90 或通过宽频一致性检查。新数据内部匹配时移除两端，匹配旧录音时移除新录音。这个方法可能漏掉极短、变调、变速的重复，也可能将相近的背景识别为重复。

### 权重与推理

```sh
curl -fL 'https://huggingface.co/ArlingtonCL2/canine-phonetic-models/resolve/main/beats_sed_dog.ckpt' -o beats_sed_dog.ckpt
curl -fL 'https://zenodo.org/api/records/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth/content' -o panns.pth
python "$E/dog-teacher-v69/assets69.py" --assets sep69
python - <<'PY'
from pathlib import Path
import json
import assets12
for name,meta in json.loads((assets12.ROOT / "assets12.json").read_text()).items():
    if name.startswith("clap/"):
        assets12.fetch(Path(name),meta["url"],meta["sha256"])
PY
python "$D/parity114.py"
python "$D/infer114.py" valid event play animals background
python "$D/overlap114.py" valid event play animals background
python "$D/cascade114.py" gate valid event play animals background
python "$D/cascade114.py" detect valid event play animals background
```

三个网络都先核对 SHA-256，再按权重模式读取。分离器使用 V69 的本地实现和 `Dog` 文本提示。主评测采用 V11 的 16 kHz 单声道、10 秒块、8 秒步长及重叠区中心切分。每块输出从 156 帧插值到 250 帧，按半精度保存。第 `j` 个窗口起点对应 `floor(25j/2)`，取 25 帧中的最大分数。窗口真值按实际半秒起点计算，只要与标注有正时长交集就算有犬声。每条录音从头重新切窗。短于一秒的片段保留一窗，其余不补最后不足一秒的尾窗。

对照根据[原作者处理步骤](https://github.com/TheronWang/canine-word/tree/38475420fcef870065d28df9367b74d63ea45589/1_preprocessing)实现。第一步将相同的 16 kHz 输入重采样到 32 kHz，用 [PANNs](https://zenodo.org/records/3987831) 第 74 类、0.05 门槛，两端各扩一秒，间隔小于一秒合并。一条极短录音补到 0.31 秒后裁回原长。保留原声和 [AudioSep](https://github.com/Audio-AGI/AudioSep) 分离声两路对照。分离声经过 16 位量化和重采样。超过 32 秒的候选按 24 秒分块，两侧各借用至多 4 秒上下文。

后三组带 BEATs 的对照都使用 5 秒步长和原生 64 毫秒帧，重叠处取最大值，门槛 0.671329140663147。间隔小于半秒的检出合并，再映射到同一套计分窗口。保留了上游脚本的整数帧取整方式。音频带宽、分离分块、后端及浮点精度与上游 NVIDIA 环境有差异。这是相同输入上的流程对照，未逐位复现原论文评测。

### 计分与盲听

```sh
python "$D/score114.py" event play animals background
for mode in overlap gate raw isolated
do
  python "$D/compare114.py" event play animals background --mode "$mode"
done
python "$D/bouts114.py"
python "$D/listen114.py"
python "$D/review114.py"
```

计分结果写入 `out114`，本地听审音频和明细映射写入 `listen114`、`review114`、`outdoor114`。分数和标注分开计算。选取数据时读取标签以限定来源、类别和音乐过滤范围。网络只获得波形，既不读取文件名和类别，也不使用新标签重新选门槛。

分阵对照使用 [V102](../dog-teacher-v102/event102.py) 的 1.5 秒静默间隔。在每条录音内分别把参考和预测分阵。单模型按连续超过门槛的 40 毫秒帧还原有效区间，最后一帧裁到实际时长。其他流程直接取输出的时间段。按先后顺序一一匹配，要求两阵中至少一对有效区间有正时长交集。只落在阵内静默处不算。此处没有给检出设时限，不预测报警延迟。主报告中另有 `background.bursts`，只合并间隔小于半秒的片段，和分阵报警数不同。

听审时先按匿名编号记录听感，再连接抽样类别。三个面板都听原声，只统一回听响度。首批室外面板每种情况抽四条，先听三秒再听中间一秒，保留加背景库之前的抽样顺序。第二批以分离后最长检出片段的中心抽三秒，匹配相同数量的随机命中，排除带音乐或人声相关标签的条目。第三批在室外原声和分离两个流程的并集中每条取一处，选最长且周围三秒没有人声和音乐标注的检出，正例要求中心在犬声区间内，等量随机抽样。录音边缘不足三秒补零。这个过程只能重放样本选择，无法确定另一位听者的判断。不要向公开目录拷贝音频或本地映射。

置信区间按录音、狗、上传者或原频道整组重抽 10,000 次，种子 11401。取 2.5% 和 97.5% 分位数，分母为零的重复不参与该项。区间反映这批来源上的抽样波动，未涵盖潜在重合、标注误差及场景变化。

阈值可行性检查只做统计。若有 `n` 个正例，召回率 95% 至少需命中 `ceil(0.95n)` 个。达到该数量时，得分不低于最后一个必要正例的所有负例都会入选，包括平分的负例。若这个数大于 `floor(n/19)`，即使全部正例都命中也无法同时达到 95% 精确率。此检查没有输出新的门槛，结论只适用于这批样本、这个分数和单一阈值规则。
