# V14 复算和训练路径

## 复算已发布的结果

在版本目录执行 `python3 replay14.py`。脚本只用 Python 3.11 标准库，按匿名折外判断重算三个分区的精确率、召回率和 F1，检查录音数和窗口数，核对查重、边界调整和分组错误计数。这只能验证记录的内部一致性，不会重新跑音频。开发分数没有经过新测试集验证。

## 准备训练数据

在单独的工作副本中保留上游训练产物和代码。由 [V13 训练说明](../dog-teacher-v13/REPRODUCE.md)准备分区、模型特征、犬声分支开发预测和固定的家庭原始编码器分数。`PYTHONPATH` 依次包含 V14、V13、V12、V11、V8、V6 和 V10。下文 Bash 变量 H、Q、D、S 指这四个最新版本目录的绝对路径。在含 cache10 的工作区运行。安装 [Python 依赖](requirements.txt)，为训练副本新建空 models 和 results，保留原版文件用于比对。部分脚本会跳过已有结果。

上游资料包括 [DCASE 家庭声景](https://huggingface.co/datasets/wangxu26/dcase-task4)、[AudioSet](https://research.google.com/audioset/download.html) 训练标签及 [AudioSet 镜像](https://huggingface.co/datasets/agkphysics/AudioSet)的固定版本。使用合规取得的资源。原始音频、源文件清单、预训练权重及本地训练权重均未上传。有的链接会失效，部分数据需要申请权限，缺少原始次序时不能直接套用存档中的行号或掩码。

- 选用 metadata/train 下的家庭训练清单。准备源归档 meta.tar.gz，refs/labels 下的 class_labels_indices.csv、balanced_train_segments.csv、unbalanced_train_segments.csv 和 agk.info。最后一个文件是 weakdata14.py 所列版本的含文件大小的仓库元数据。需要 V12 的排除清单和 background12/pool.json。
- 读取训练分区声景和已筛选的家庭训练片段。已划出的评测部分只提供无标签波形用于查重。按下面顺序建立新增缓存和排除掩码。重新下载时，核对 [合成录音摘要](results/synthetic14.json)、[家庭录音摘要](results/domestic14.json)和[审计](AUDIT.md)。数据有变动需重做分区与审计。

```sh
python "$H/domain14.py" desedsynth
python "$H/domainlabel14.py"
python "$H/weakdata14.py"
python "$H/weakpages14.py" --audio
python "$H/domainprep14.py" previous domestic synthetic
python "$H/marks14.py"
python "$H/marks14.py" domestic synthetic
for task in pilot evaluation development additional internal calibration
do
    python "$H/shared14.py" "$task"
done
python "$H/support14.py" pilot14 eval_duplicates14 dev_duplicates14 new_duplicates14 calibration_duplicates14 internal_duplicates14
python "$H/clean14.py"
python "$H/clean14.py" --extra
python "$H/groups14.py"
python "$H/auditcheck14.py"
```

## 家庭模型

使用 V11 和 V12 的特征步骤计算 synthetic 分区的 basic、additional、compact、skill12。对 domestic 至少计算 YAMNet 及 V13 的 EAT、AVES2 文件特征。全部模型在拟合前按 clean14 的掩码排除录音。只有整条标签的数据不进入逐窗训练。以下主要组合使用 V13 的 tag13_eat 和 tag13_aves 两个无需家庭标签训练的原始分数。

```sh
python "$H/learner14.py" s14_tag s14_ced s14_wild s14_cat s14_eco s14_zoo
python "$H/learner14.py" w14_rm w14_all w14_event w14_near w14_aux w14_back w14_reliable
python "$H/aggregate14.py" minimal14 --local full
python "$H/bytype14.py" realtypes14 w14_all w14_rm w14_aux w14_near w14_reliable w14_back
python "$H/learner14.py" w14_mix w14_sim w14_synthetic
python "$H/aggregate14.py" syntheticgate14 --local full new
python "$H/bytype14.py" syntypes14 w14_all w14_near w14_mix w14_sim w14_event w14_synthetic
python "$H/edge14.py"
python "$H/learner14.py" s14_home_dog s14_home_cat s14_weak_dog s14_weak_cat
python "$H/aggregate14.py" homegb14 --scene home --local full
python "$H/aggregate14.py" weakgb14 --scene weak --local full
```

[场景和定位组合](aggregate14.py)默认把相似录音放在同一折。早期 gate14、domgate14、domplus14、domyamgate 和 broad14 对照没有这一步，复算旧对照才用 `--separate`。早期的 w14_shape 和 tilecheck 等表用于探索，没有作为家庭最终选择。分析不同误差来源时，先确认每张表所使用的模型和分母。

## 犬声模型

需要 [WavLM Base Plus](https://huggingface.co/microsoft/wavlm-base-plus) 的固定版本，assets14.py 会检查每个文件的 SHA-256。`--check` 只核对已有文件。本轮在 Apple MPS 提取 WavLM 特征，用 CPU 训练定位模型。不同设备的低位数值会有差异。

```sh
python "$H/assets14.py"
python "$H/speech14.py" strong valid --device mps
python "$H/cochlea14.py" strong valid
python "$H/compose14.py" b14_shape tags cochlea atst passt --epochs 11 --seeds 1433 1439 1447 --device cpu
python "$H/compose14.py" b14_wav tags acoustic phones --epochs 12 --seeds 1481 1483 1487 --device cpu
python "$H/review14.py" 200
python "$H/gated14.py" check200 b14_review200_x100 b14_shape b14_wav
python "$H/record14.py"
python "$H/replay14.py"
```

record14.py 从当前缓存和折内拟合参数生成匿名表。replay14.py 校验本次发布的固定结果。如果更换来源、浮点实现或训练配置，先单独报告新结果，避免沿用历史断言。
