# V87 把整段复核和连续发声修正接入单条推理

家庭分支沿用 [V67](../dog-teacher-v67/) 的时间分数，减去 [V78](../dog-teacher-v78/) 在 666 条历史开发录音上选出的 0.481635。再用 [V86](../dog-teacher-v86/) 的整条分数，低于 −1.5 时取消报警。犬声分支从 V68 开始，用 V74 的连续状态和 V75 的多尺度区域修正，沿用 [V76](../dog-teacher-v76/) 的 `either`。两条分支都只使用音频，需要预先指定分支。

这套组合在原有 997 条家庭录音上损失较多命中。[V88 历史复测](../dog-teacher-v88/)给出实际代价。建议保留 V67 的原始分数作对照。

## 实现核对

[折外复算](fit87.py)逐一核对 V74 和 V75 的原分数、V76 的融合结果、V86 的独立整条复核器。家庭主方案只用历史开发组来估计最终报警线。`folds87.json` 中的 `cal` 和 `weak` 是 V86 在 V68 上的对照，不能当作 V87 在这两个分区的成绩。另在全部可用开发录音上生成用于新文件的[阈值](results/rule87.json)。

通过 V67 的通用声学缓存，在没有文件名和标注的副本上重算[家庭 11,168 窗](results/home_replay87.json)和[犬声 1,903 窗](results/voice_replay87.json)，没有改变判定。家庭缓存含开发统计之前排除的重复录音。从两条 WAV 单独重建输入，[家庭 19 窗](results/home_single87.json)和[犬声 12 窗](results/voice_single87.json)判定一致，犬声分数最大偏差约 0.00116。另以双声道短音频和 12.37 秒音频验证补查尾窗，[结果](results/cli87.json)符合预期。

## 使用

需要 [V68](../dog-teacher-v68/) 的本地模型和依赖，并按实验目录放好 V55、V74、V75、V86 训练产物。仓库不分发这些权重。默认资源路径指向相邻的 V68 目录。服务器离线推理与端侧整数模型分别维护。

```sh
python run87.py sample.wav --branch home --device mps --scratch "$SCRATCH"
python run87.py sample.wav --branch voice --device mps --scratch "$SCRATCH"
python reports87.py
```

默认一秒窗、半秒移，短录音至少一窗。`--cover-tail` 在有余量时多检查末尾一秒。正式复测关闭此选项。`reports87.py` 用标准库核对已有报告。完整训练工作区依次运行 `fit87.py` 与两条分支的 `check87.py`，参数同 V68，再以 `cli87.py --device mps --scratch "$SCRATCH"` 测试安装后的命令行。
