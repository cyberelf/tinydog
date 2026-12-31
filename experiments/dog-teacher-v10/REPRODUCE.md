# V10 运行与复核

## 直接复核分数

在本目录运行 `python3 replay.py`，需要 Python 3.11 或更新版本。脚本核验冻结清单，并从去掉文件名的逐录音计数重新汇总精确率、召回率、F1、分段与文件级统计。模型目录存在时也验证权重哈希。安装 NumPy 后，`python3 intervals.py` 可重新计算分组配对区间。这两步仅核对汇总，重新定位需要完整音频和模型。

## 本机输入新录音

使用完整实验包，目录 dog-teacher-v6、dog-teacher-v8、dog-teacher-v10 并列。V6 需要 encoder 目录中的类别表、ATST 和 fPaSST 权重，以及 weights 目录中两路同名的专家权重。V8 需要 eff/mn10.pt 和 eff/mn40.pt。V10 需要 models 目录中的新训练权重及 results 中的配置。公开源码不含这些权重和录音。

```sh
python -m pip install -r requirements.txt
python infer.py recording.wav
python infer.py --branch strong --device mps recording.wav
python infer.py --mode valley recording.wav
```

默认分支 room，用于家庭环境的广义犬声。strong 对应 Barkopedia。使用 CPU 时省略设备参数。输入在本地解码、转成 16 kHz 单声道，支持多个文件。每个文件输出一行 JSON，events_seconds 保存秒为单位的起止时间对，count 是检测片段数。同一条录音始终作为一个连续时间轴处理，长录音会增加内存用量。valley 模式增加显式音量谷底惩罚。

## 完整重训

本轮使用 Python 3.11、PyTorch 2.8、Apple Silicon MPS，推理头在 CPU 计算。不同设备和运行环境可能产生浮点差异。需要完整的 [V6](../dog-teacher-v6/) 和 [V8](../dog-teacher-v8/) 依赖，包括 V6 的分区文件、sources.csv、两份 scores 和 truth NPZ，以及 V8 的两张历史判定表和排除清单。依照上游许可获取数据和第三方权重。

将 V6、V8、V10、RUN 设为绝对目录。RUN 使用新的可写数据目录，V10 指向新的源码副本。复制 .py 文件并建立空的 models、results 两个子目录，将原实验的 frozen.json 留在原目录。新副本需单独生成锁定文件。特征缓存按目录复用，切换数据或编码器时使用新的 RUN。已有音频和校验通过的 TSV 时可以跳过相应下载。

```sh
cd "$RUN"
export PYTHONPATH="$V10:$V8:$V6"
export DEVICE=mps
python "$V6/fetch.py"
python "$V6/newdata.py" real fresh meta
python -c 'from resources import FILES,fetch; [fetch(p) for p in FILES if p.endswith(".tsv")]'
python "$V10/test_events.py"
python "$V10/frames.py" room cal strong valid fresh test --device "$DEVICE" --assets "$V8"
python "$V10/targets.py"
for branch in room strong
do
  python "$V10/train_events.py" "$branch" --device "$DEVICE"
done
python "$V10/decode_events.py" cal valid
for part in cal valid
do
  python "$V10/tune.py" "$part"
  python "$V10/calibrate.py" "$part"
done
python "$V10/freeze.py"
python "$V10/predict.py"
python "$V10/grade.py" --v6 "$V6" --v8 "$V8"
python "$V10/replay.py"
python "$V10/intervals.py"
python "$V10/notifications.py"
python "$V10/recheck.py" --v6 "$V6" --v8 "$V8" --device "$DEVICE"
```

训练与开发集缓存依次为 room、cal、strong、valid。完整评测是 fresh 和 test。训练脚本只允许 room 和 strong。推理产生两套输出后才在 grade.py 加载原始评测时间标注。只有计分阶段会读取旧版二值判定，生成历史对照。grade.py 还会断言旧版家庭峰谷法的两档命中数为 307、226，保证对照可重现。改用其他评测集时需重建清单和评测流程。

计分脚本另存本地 local 目录，用于逐条检视。公开结果中的 fresh.csv 和 test.csv 按录音、模型保存原始计数。prediction_hashes.json 中的哈希用于核对同一次推理产物。校准和训练过程见 confirm_*.json、choice_*.json、room_*.json、strong_*.json。recheck.py 在 5 段家庭录音、2 段 Barkopedia 录音上从原始波形重新提取特征并比对全部起止时间，其中最长录音约 75.8 秒。本次 [CPU](results/recheck_cpu.json) 和 [MPS](results/recheck_mps.json) 均与批处理一致。
