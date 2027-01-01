# V68 把两条候选流程用于单条录音

同一套程序支持两个目标。`home` 面向家庭环境，`voice` 面向犬类发声专集。程序需要调用方明确选择，录音文件名与来源都不参与分数计算。

|折外开发结果|命中|误报|漏报|精确率|召回率|
|---|---:|---:|---:|---:|---:|
|[家庭](results/home_folds68.json)|740|109|111|87.16%|86.96%|
|[犬声](results/voice_folds68.json)|860|52|48|94.30%|94.71%|

家庭选用 [V52](../dog-teacher-v52/) 的 `anchor_tracks_contrast`。相比逐窗错误最少的另一组合，它多漏 4 个窗、多误报 5 个窗，在只有整段标签的 1,201 条家庭录音中，误报录音从 6 条降至 4 条，阴性录音中的误报窗从 36 个降至 22 个。犬声选用 [V51](../dog-teacher-v51/) 的 `language_time`，结合人声表征与定位校正。两项选择都参考了开发结果，不能用同一表格证明泛化提升。

## 运行

按 [V67 的模型说明](../dog-teacher-v67/) 放好基础模型。额外需要 V18 的 `eff18`、V29 的 `whisper29` 资源和 V27、V29、V31、V33、V39 等版本训练生成的模型。各版本放在同一父目录中，名称沿用仓库中的文件夹名。默认资源目录为本目录下的 `assets`。脚本支持指定其他位置。

```sh
python run68.py sample.wav --branch home --device mps --scratch "$SCRATCH"
python run68.py sample.wav --branch voice --device mps --cover-tail --scratch "$SCRATCH"
```

`margin` 大于或等于零时，`detected` 为真。默认只处理完整一秒窗，步长半秒，不满一秒的录音按一窗处理。`--cover-tail` 在有剩余时补查以文件末尾结束的一秒，单独标记为 `tail`。一声犬吠跨两窗可能触发两次，同一窗口无论有几声都只判定一次。正式评测保持默认规则。

[整机测试](cli68.py)使用 24 kHz 的双声道合成信号。0.41 秒得到一窗。12.37 秒得到 23 个常规窗口，补查再增加 11.37 至 12.37 秒一窗。两条分支的常规判定都未改变。[测试记录](results/cli68.json)

## 校验

[训练程序](fit68.py)在 5 个家庭开发折和 3 次各 5 个犬声频道折中，逐项核对 [单独计算的规则](model68.py) 与原来整套候选的分数。先检查折外结果，随后才用全部可用开发录音拟合用于新文件的[家庭参数](results/home_rule68.json)与[犬声参数](results/voice_rule68.json)。分歧校正的线性核化为一个系数向量，无需保存训练录音的特征。

复用 V67 去掉文件名与标注的缓存，另保留声轨、语音和通用声音模型的固定输出，重建额外的分类和融合分数。[家庭 11,168 窗](results/home_replay68.json)与[犬声 1,903 窗](results/voice_replay68.json)均未改变判定。另各取一条 WAV 从空缓存运行，[家庭 19 窗](results/home_single68.json)与[犬声 12 窗](results/voice_single68.json)通过。缓存包括正式开发统计排除的重复录音。

执行 `python3 reports68.py` 与 `python3 ../dog-teacher-v67/tail67.py` 可用标准库检查报告与窗口规则。训练与缓存检查需要完整工作区。在 V67 工作区中把本版副本 `X68` 放到 `PYTHONPATH` 的最前面。

```sh
python "$X68/fit68.py"
for branch in home voice
do
    python "$X68/check68.py" "$branch" --v8 "$A" --reuse-fixed
    python "$X68/check68.py" "$branch" --v8 "$A" --single --scratch "$SCRATCH"
done
```

本地离线模型装好后可执行 `python cli68.py --scratch "$SCRATCH"`。仓库不分发权重和录音。
