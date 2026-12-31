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

代码归档不上传原始录音、第三方权重或历史训练产物。要核对数据、权重依赖和历史评测限制，请先读[运行说明](docs/replay.md)。各版本按本次归档时间分别提交，实验过程见[研究记录](docs/history.md)。
