# V23 同时有喘气和说话时，模型容易混淆声源

用 17 只狗的玩耍录音做五折验证，每只狗只属于一个验证折。14,933 个窗口中，9,645 个带目标犬声标注。原模型在接触这些录音前已固定。新模型每次只用其余折训练，加入频带能量、呼吸节律和周期性等信息。

|玩耍录音中的判断|原模型|在其他狗上训练的新模型|
|---|---:|---:|
|有喘气且没有其他目标发声的 8,457 窗中，检出数|4,783|7,154|
|有人声且没有目标犬声的 1,530 窗中，误报数|90|334|
|全部窗口的精确率|92.62%|85.99%|
|全部窗口的召回率|60.41%|86.07%|

两列的训练数据和特征都有变化。要单看节律特征的作用，应对照同样使用玩耍录音训练的[基础特征](results/grid_broad.json)和[加入节律后](results/added_broad.json)的 `direct` 行。同口径下，检出的喘气窗口从 7,106 个增至 7,154 个，人声误报从 327 个增至 334 个。喘气可以和人声同时出现。每个窗口的判定只计一次。这里的广义犬声口径见 [V19](../dog-teacher-v19/)。

## 换到家庭录音后怎样

随后用全部玩耍录音训练专门识别喘气、低吼、人声等声音的七个模型，加入家庭逐窗系统。仍用 587 条带时间标注的家庭开发录音按关联组交叉验证。原系统有 114 窗误报和 111 窗漏报，加入全部七项后有 114 窗误报和 115 窗漏报。详见[逐项结果](results/transfer23.json)和[配对区间](results/intervals23.json)。没有重测历史测试集。

## 复算与训练

本目录运行 `python3 replay23.py`，复核五折和逐犬统计能否分别加回总数。运行 `python3 ../dog-teacher-v16/paired16.py .`，用匿名判定复算家庭结果。原始声音和逐犬身份不随代码分发。

在具备 [V19 玩耍录音](../dog-teacher-v19/) 和 [V21 特征](../dog-teacher-v21/) 的训练工作区，将本版独立副本 `Y` 加到 `PYTHONPATH` 最前。`E` 和 `U` 分别指 V18、V21 目录。

```sh
mkdir -p "$Y"/{models,results}
python "$E/efficient18.py" play
python "$E/repeat18.py" play
python "$U/coarse21.py" play
python "$Y/rhythm23.py" play valid strong cal weak room
python "$Y/trials23.py" old grid rhythm added
python "$Y/transfer23.py" transfer23 w23_grid_pant w23_added_pant w23_rhythm_pant w23_added_broad w23_grid_vocal w23_grid_grunt w23_grid_human
python "$Y/record23.py"
```
