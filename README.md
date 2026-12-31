# TinyDog · 犬声检测实验

从能装进 ESP32 的整数 C 代码，到使用长上下文的离线教师模型。给一段录音，每 0.5 秒判断过去 1 秒是否含犬声。目标是精确率和召回率同时达到 95%，包括真实家庭环境。

**[版本、思路和结果](docs/history.md) · [离线自检和运行](docs/replay.md) · [ESP32 接入](experiments/dog-heuristic-v2/esp32/) · [历史实验源码](experiments/)**

```sh
git clone https://github.com/cyberelf/tinydog.git
cd tinydog
python3 tools/check.py
python3 tools/detect.py mono16.wav --size micro
```

快速检测使用 H2 整数 C 版，输入为 16 kHz 单声道 16 位 PCM WAV。需要 Python 3.11+ 和 C11 编译器。离线教师与端侧检测器是不同模型，精度与计算成本差别很大。

## 最新结果

家庭录音上，V9 让 136 段含犬声录音中的 132 段至少命中一个正窗。主指标仍按一秒窗口打分，精确率和召回率没有同时达到 95%。

|评测与模式|精确率|召回率|F1|误报|漏检|
|---|---:|---:|---:|---:|---:|
|家庭 997 段 · V6 补检|88.12%|82.17%|85.04%|205|330|
|家庭 997 段 · V8 补全训练标签|87.93%|93.30%|90.54%|237|124|
|家庭 997 段 · V9 主模式|87.57%|94.38%|90.85%|248|104|
|家庭 997 段 · V9 精确率优先|93.85%|84.98%|89.20%|103|278|
|Barkopedia 345 段 · V8 犬吠专用|90.87%|92.13%|91.50%|167|142|

最后一行对应单独的检测目标。两批数据均已用于多轮研究，结果属于历史复测。家庭集排除 75 段已知上游训练来源重合后，V9 主模式 F1 为 90.74%。听审未改动任何评测标签。

**[交互对照图（下载后打开）](experiments/dog-teacher-v8/results/comparison.html) · [V8 / V9 对照与局限](experiments/dog-teacher-v8/) · [62 段录音核查](experiments/dog-teacher-v8/audit/) · [训练命令](experiments/dog-teacher-v8/REPRODUCE.md)**

无需录音或第三方权重即可核对以上分数，执行 `python3 experiments/dog-teacher-v8/replay.py`。

代码归档不上传原始录音、第三方权重或历史训练产物。要核对数据、权重依赖和历史评测限制，请先读[运行说明](docs/replay.md)。各版本按本次归档时间分别提交，实验过程见[研究记录](docs/history.md)。
