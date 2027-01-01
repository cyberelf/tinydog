# V64 一次查询哪些声音会影响犬声定位

[DOOM-SED](https://ybando.jp/projects/doom-sed/) 接受一组候选声音的名称。把相同录音分别与三个列表一起输入。第一个只有 Dog，第二个为 Dog 加九种家庭声音，第三个有七种犬类发声和 Dog、Cat、Speech。全程固定模型参数。

|取一秒内的最高分，按窗口排序的平均精确率 AP|犬声开发集|家庭开发集|
|---|---:|---:|
|只问 Dog|51.05%|77.03%|
|在十种家庭声里取 Dog|50.94%|85.31%|
|在细分类别里取 Dog|47.44%|83.68%|
|在细分类别里取 Bark|79.91%|72.54%|

在犬声开发集里 Bark 的排序比 Dog 好，在家庭开发集里次序相反。AP 反映分数对所有窗口的排序，无法代替固定阈值下的精确率和召回率。另有[犬声](results/valid_probe64.json)、[家庭](results/cal_probe64.json)整段、平均与中值滤波对照。模型用过 AudioSet 强标注，需考虑与其他 AudioSet 来源的潜在关系。

## 一起用能改善原系统吗

|按原始时间标注逐窗计数，命中 / 误报 / 漏报|犬声|家庭，扩充训练录音|
|---|---:|---:|
|只用 Dog 单项特征训练新分类器|607 / 359 / 301|625 / 237 / 226|
|只用三组输出及声源分差|818 / 94 / 90|680 / 168 / 171|
|既有声学特征对照|842 / 70 / 66|739 / 113 / 112|
|叠加三组原始输出|842 / 69 / 66|738 / 120 / 113|
|原多模型系统|857 / 54 / 51|740 / 114 / 111|
|再加两组新分类器|856 / 54 / 52|737 / 113 / 114|

沿用频道或来源分组，按一秒窗每半秒移动一次。加入整套系统后犬声多漏 1 窗，家庭少误报 1 窗、多漏 3 窗。见[犬声](results/b64.json)、[家庭基础训练](results/w64.json)、[扩充训练](results/w64more.json)和[分组差值](results/intervals64.json)。开发评估没有重测原目标录音。

## 推理与复算

[模型来源及校验值](model64.py)固定了 [权重版本](https://huggingface.co/b-sigpro/doom-sed/tree/075500342be2b3b574c9150dfec5d14b44bd4f10)、BEATs 和文本塔，复用 V12 的 CLAP unfused。用 [m3l 原实现](https://github.com/b-sigpro/m3l/tree/d54862f9507a0700a82b43fca8cc561b2974f3aa) 在两条合成信号上校验[本地 MLX 实现](metal64.py)，时间分数的相对二范数误差为 [FP32](results/float64.json) 0.00000121 和 [混合精度](results/half64.json) 0.000430。十秒内 156 个输出，每格 64 毫秒，最后 16 毫秒并入最后一格。按每格与目标窗的重叠长度计算加权平均。

在 V14、V24、V27、V32 的完整训练工作区内，把 V64 副本加入 `PYTHONPATH`。准备 m3l、aiaccel、einops、torchvision 与 MLX。执行 `model64.py --fetch --reference`，再运行 `proof64.py` 和 `proof64.py --half`。第一步会下载第三方权重，使用前请查阅相应条款。特征和分类器训练顺序如下。

```sh
python "$X64/encode64.py" valid cal strong room weak animal extra --batch 4
python "$X64/contrast64.py" valid cal
python "$X64/fit64.py" b64 w64 w64more record
```

在本目录运行 `python3 ../dog-teacher-v16/paired16.py .` 可离线复核窗口统计。
