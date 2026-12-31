# TinyDog 实验版 · ESP32 犬声检测

当前版本用于接入麦克风和测试资源占用。新家庭录音的 18,724 个窗口中，模型报出 4,687 个阳性，其中 1,237 个有犬声，误报 3,450 个，另漏掉 614 个。精确率 26.39%，召回率 66.83%，F1 为 37.84%。在 Barkopedia 历史测试集上分别为 76.29%、83.43%、79.70%。**现阶段不宜直接触发家庭告警。**

## C++11 接入

保留 esp32 目录的三个头文件。只需包含 detector.hpp，系数已写入 coefficients.hpp。无需同时链接 TensorFlow Lite Micro 或加载 .tflite 文件。在输入任务启动时调用一次 initDog，每个有符号 16 位单声道 PCM 采样调用一次 feedDog，采样率 16 kHz。

```cpp
#include "esp32/detector.hpp"

static tiny_dog::Detector detector;

void initDog() {
    detector.begin();
}

bool feedDog(int16_t sample, bool& dog, float& score) {
    return detector.push(sample, dog, score);
}
```

仅当 feedDog 返回 true 时读取 dog 和 score。dog 为本窗口的判断，score 为加权输出分数，不能当作概率。当前阈值为 −0.8515577。每路音频各自使用常驻的 Detector 实例。流中断或切换录音时调用 detector.reset()。若使用 I²S 的 24 位或 32 位原始值，先按麦克风的数据格式转换为 16 位 PCM。

- 推理单位为 1 秒。FFT 为 512 点，每 320 个采样产生一帧，共使用 49 帧和 64 个梅尔频带。首个分数在第 15,872 个采样后可用，此后每 8,000 个采样更新一次。离线短文件会补零，流式接口不自动补零。
- 采用窗内峰值与各帧频带均值做归一化。特征计算使用浮点数。INT8 网络有 4 层卷积和 1 个全连接层，对 5 个时间段的反量化分数取 0.75 倍最大值加 0.25 倍均值。
- 模型 edge_fast_distilled.tflite 为 17,216 字节，11,993 个可训练参数，每次网络前向约 627,408 次乘加，不计音频特征提取。输入张量为 [1,49,64,1]，量化参数见 levels.json 的 models.edge_fast_distilled。
- 主机上 sizeof(Detector) 为 30,696 字节，不含采集缓冲区、调用栈和其他固件开销。请在采集回调之外处理推理并为采样留足缓冲。尚未在 ESP32 上测量总内存、Flash、时延和功耗。
- 主机用 clang++ -O3 与 TensorFlow Lite 整数算子对照。同一量化输入下 5,120 个 INT8 输出逐个一致。从 PCM 独立计算特征后，1,024 个单窗和 63 个流式判定均一致，单窗最大分数误差约 0.00243。详见 results/cpp_check.json。

## 两个版本的取舍

首轮用相同样本训练 8,832、17,216 和 26,208 字节三种网络，每种都比较直接监督和蒸馏。各训练 16 轮，同一种结构共享随机种子和训练样本。用训练集的 256 个样本校准量化参数。在两个开发集上综合选择网络，在与最佳得分相差 0.007 以内的候选中优先取最小模型。首轮选中 fast_distilled。

查看首轮结果后增加了归一化实验，所以新家庭录音对后续学生模型只属于探索性评测。两个 fast 版本的网络大小相同。表中是在同一批 997 段录音上用各自开发集阈值得到的结果。

| 训练方式和前端 | 精确率 | 召回率 | F1 | 误报窗口 | 漏检窗口 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮蒸馏 fast_distilled | 24.51% | 71.80% | 36.55% | 4,093 | 522 |
| 窗内归一化及蒸馏 edge_fast_distilled | 26.39% | 66.83% | 37.84% | 3,450 | 614 |

同为窗内归一化的 fast 网络，用硬标签训练时 F1 为 36.83%，加入教师后为 37.84%。只比较了一个配对随机种子。蒸馏的改善有限，无法弥补和教师之间的差距。默认交付第二行的模型和头文件。精简包只包含这个版本的模型文件，levels.json 保留了对照组配置。

完整包内可在顶层目录用以下命令运行。

```sh
python student/verify.py
python student/run.py sample.wav
python student/run.py sample.wav --model fast_distilled
```

完整包包含研究用训练产物，不含源录音。训练数据包括 [Barkopedia](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection)、[DCASE 2022 Task 4](https://dcase.community/challenge2022/task-sound-event-detection-in-domestic-environments)、[ESC-50](https://github.com/karolpiczak/ESC-50) 和 [CatMeows](https://huggingface.co/datasets/zeddez/CatMeows)。使用和分发前请核对上游许可，部分数据标有非商业使用限制。
