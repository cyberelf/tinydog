# ESP32 V5 家庭版 · 连叫片段采集

把[三秒确认规则](../dog-esp32-v5-post/README.md)接到 [V5](../dog-esp32-v5/) 的流式检测器，输出带时间戳的原始 PCM 和判定记录。保留整阵声音是为了后续分析音高、长短、间隔和情境。本次没有验证犬种、情绪或语言含义。

## 从原始波形验证

使用上一轮冻结的门槛，未重新训练。主机上的 TFLite Micro 重新处理 2,250 条录音，42,373 个分数均与归档一致。每个设置都通过固件同款 C++ 录音模块和接收器回放，校验输出 PCM 的每个采样点、片段边界、确认和报警标志。另写出并读回 73 个 WAV。每条录音结束时冲刷缓存，录音间重置。

|来源|设置|整阵保留|整阵未检出|截掉起声 / 结尾|背景报警|1 秒内新报警|
|---|---|---:|---:|---:|---:|---:|
|[DCASE 997 条](results/fresh-capture.json)|原门槛|180 / 190|7|0 / 3|365|112|
|DCASE|优先保留|179 / 190|9|0 / 2|291|111|
|DCASE|混合确认|176 / 190|10|1 / 3|262|109|
|[DESED 去重 666 条](results/anonymous72-capture.json)|原门槛|116 / 127|8|0 / 3|203|67|
|DESED 去重|优先保留|116 / 127|9|0 / 2|164|70|
|DESED 去重|混合确认|115 / 127|10|0 / 2|145|69|
|[家庭开发集 587 条](results/cal-capture.json)|优先保留|96 / 112|12|4 / 0|190|48|

整阵保留要求有一个确认窗与标注相交，且同一片段覆盖从第一段起声到最后一段结束。标注间隔小于 1.5 秒算一阵。相邻窗可由同一声产生。背景报警只计整条无犬声标注录音，在 DCASE 上合计约 2.37 小时。这些是历史录音，不能据此推算真实家庭每天的提醒次数。开发集参与过门槛选择。

固件采用 preserve 设置，以保留短叫为优先。DCASE 的 16 阵单段且不超过 350 ms 的犬声完整保留 15 阵。与原门槛相比，背景报警减少 20.3%，完整保留少 1 阵。离实用的用户提醒仍有距离。

## 设备和接收

[录音模块](capture.hpp)每半秒更新一次，沿用 1 秒窗。单窗达到高门槛或最近五窗中三窗达到原门槛且当前命中时确认。ESP32 保留 6 个半秒块，共 96,000 字节，按 4,000 字节的页分配，只进行对齐的 32 位访问。每个确认可选中之前 3 秒，录制期间普通命中将结束时间延到该窗结束后 1.5 秒。只向本地 UART1 发送入选音频，无网络上传。

[设备自检](results/device.json)在 ESP-IDF 5.4.1 和 Xtensa QEMU 下完成。2 MiB Flash，无 PSRAM。固件文件 1,617,440 字节，录音状态另占 240 字节，初始化后尚余 29,760 字节可按字节访问的内部内存。QEMU 的一次临时输入测试使用 10 秒 DCASE 连叫录音，第一声标注起点 3.596 秒，4 秒时确认。UART1 接收到 288,640 字节，解包后的 144,000 个采样与输入的第 1 至 10 秒逐个相同。验证固件从 Flash 读入录音，正式固件只读 I²S。尚未实测麦克风、连续运行、推理耗时、功耗或串口物理链路。

- [接收程序](receive.py)连接 GPIO17 的独立 3.3 V UART RX，921600 波特率，8N1。UART0 以 115200 输出日志。I²S 引脚和格式沿用 V5。使用前核对模组可用引脚。
- 半秒块在决定保留后按原始时间顺序传送，约落后音频时间 2.5 秒。相交片段合并。报警可提前输出。接收器仅在收到正确结束帧后把文件标为完成。异常重启、丢帧或断流可能损失待发音频，已接收的残段标为 partial。按结束标记等待完成后再关闭。
- 每个小端序数据包的 28 字节头由 TDG5PCM1、四个 uint32（流编号、半秒块序号、样本数、标志）和 float32 原始分数组成。之后是 PCM16LE 和覆盖头及负载的 CRC32。标志位定义见 [capture.hpp](capture.hpp)。WAV 旁的 CSV 记录每个块结束时的分数及判定。片段可能包含周围人声。
- [离线程序](offline.py)在 macOS arm64 上使用 V5 私有推理包和同一录音实现，允许选择 any、preserve、hybrid。主机库处理完成的有限长输入，现场接收程序则逐块写文件。

## 复核

本目录运行 `python3 check.py` 可用标准库检查汇总。编译和测试使用独立空临时目录 T，根目录为 P，另按 [V5 复现说明](../dog-esp32-v5/REPRODUCE.md) 设置 C、E、TMPDIR、TMP 和 TEMP。以下命令按 macOS、Python 3.11 和 C++17 编写。

```sh
c++ -std=c++17 -O2 -fPIC -shared -I../dog-esp32-v5-post simulate.cc -o "$T/sim.so"
CAPTURE_LIBRARY="$T/sim.so" python3 test_capture.py
python3 offline.py input.wav "$T/clips" --library "$T/sim.so" --bundle "$P/../dog-esp32-v5"
python3 receive.py "$T/received" --port "$SERIAL_RX"
```

[输入回放](pcm.py)依赖 V5 私有数据包、归档 cache10、验证过的 DCASE fresh.tar.gz，以及 NumPy 1.26.4、SciPy 1.17.1、SoundFile 0.13.1。[验证程序](validate.py)需要前一步的临时 PCM、推理结果和主机库。只有实际接串口时才需要 pyserial。

```sh
python3 pcm.py cal fresh anonymous72
python3 validate.py cal fresh anonymous72
```

[构建脚本](stage.py)复制 V1 工程到新目录并核对 V5 家庭版模型和头文件的摘要。在 ESP-IDF 5.4.1 环境运行以下命令。使用锁定的 esp-tflite-micro 1.4.4、esp-nn 1.6.0 和 Espressif Xtensa QEMU。

```sh
python3 stage.py "$T/esp"
idf.py -C "$T/esp" -DIDF_TARGET=esp32 build
python3 ../dog-esp32-v1/tools/boot.py "$T/esp/build"
```

仅用于复核的一次性固件必须和交付固件分开。这个命令会将本地输入嵌入验证镜像。不要分发该镜像。

```sh
python3 stage.py "$T/probe"
python3 fixture.py "$T/probe" "$T/audio/fresh/287.pcm"
idf.py -C "$T/probe" -DIDF_TARGET=esp32 build
python3 boot_fixture.py "$T/probe/build"
python3 receive.py "$T/qemu-clips" --wire "$T/probe/build/fixture-wire.bin"
```
