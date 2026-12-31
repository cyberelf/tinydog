# V12 复核和训练记录

## 复算历史结果

在本目录执行 `python3 replay12.py`。使用 Python 3.11 或更新版本，只依赖标准库。保留仓库里各实验目录的相对位置。程序校验配置、代码、匿名逐窗表及摘要，逐行核对与 V11 共用的录音序号、起点、真值和旧预测。模型文件存在时一并验证。匿名表中的 frame 为半秒步数，从 0 开始。

`frozen.json` 记录预测前确定的分支、阈值、依赖代码和权重摘要。`results/sealed.json` 记录预测完成时两个数组文件的摘要。计分脚本要求两份预测完整，随后才载入参考标签。哈希用于核对具体版本，不能独立证明研究者从未接触过同一测试集。原始预测数组、数据缓存和模型权重未随源码公开。

## 用完整模型包处理音频

本机完整目录 dog-teacher-v6、v8、v10、v11、v12 并列。V6 需要 encoder 和 weights，V8 需要 eff 和 yamnet.h5。V11 与 V12 需要与锁定清单一致的 models 和 results。已准备这些文件时可运行以下命令。

```sh
python3 -m pip install -r requirements.txt
python3 assets12.py --check
python3 infer12.py recording.wav --branch room12 --device cpu
python3 infer12.py recording.wav --branch vocal12 common12 --device mps
```

`assets12.py` 去掉 `--check` 后可下载三套 [PretrainedSED](https://github.com/fschmid56/PretrainedSED) 权重、[CED](https://huggingface.co/mispeech/ced-base) 和 [FlexSED](https://huggingface.co/Higobeatz/FlexSED) 权重并核验哈希。加 `--training` 还会下载 [CLAP](https://huggingface.co/laion/clap-htsat-unfused) 文字查询资源。请按提供方的许可和用途限制使用。程序使用本地实现，不执行远程模型代码。

音频按 16 kHz 单声道处理。输出包括起止秒数、距阈值的分数和 0 或 1，分数达到零时为阳性。分数未经概率校准。可用 `--scratch` 指定足够大的临时目录。长录音内部按块提取特征，结合非重叠的保留区间。离线处理会参考录音后面的声音，不能据此推断实时响应速度。

本机分别用 CPU 和 MPS 从 5 段 WAV 独立提取特征，包括跨越 10 秒边界的一段。对比每个分支的结果，两个设备各有 231 个判定与封存结果一致。相对批量输出，最大分数偏差分别约 0.0434 和 0.0107。额外的 0.331 秒静音在四个分支都给出阴性。这是抽样核验，临界分数在不同硬件和批次上仍可能改变判定。

## 训练过程

以下是实验顺序。依赖 [V11 的开发输入、基础模型及预测缓存](../dog-teacher-v11/REPRODUCE.md)，以及 [Barkopedia](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection)、[DESED](https://project.inria.fr/desed/) 和 [AudioSet Strong](https://research.google.com/audioset/download_strong.html) 的对应版本。历史归档未包含这些音频。重新训练时应在工作副本里保留旧版依赖，给 V12 新建空的 models 和 results 目录，移走副本内旧的 frozen.json。保留旧运行的原始文件。每次更换输入或模型都用独立缓存。示例中的 V6、V8、V10、V11、V12、RUN 均为预先设定的绝对路径，RUN 为数据工作目录。

1. 继承 V11 的 room、extra、cal、weak、strong、valid、fresh、test 音频缓存。只在训练部分增加外部动物声。补充无时间标注的录音时先排除已知频道、视频和重复波形，V2 的公开评测录音也进入排除名单。公开评测包的事件表不参与训练。

```sh
cd "$RUN"
export PYTHONPATH="$V12:$V11:$V8:$V6:$V10"
export DEVICE=mps
export ASSETS="$V12/assets"
python "$V12/assets12.py" --training
python "$V11/animaldata.py" --audio
python "$V11/animalprep.py"
python "$V11/publicdata.py"
python "$V11/reserve.py"
python "$V12/unseen12.py" --prepare
python "$V11/encode11.py" animal supplement --assets "$ASSETS" --v8 "$V8" --device "$DEVICE"
python "$V12/prep12.py" strong valid room extra animal supplement cal weak
```

2. 提取补充特征。强标注用起止时间训练。weak 只有整段标签，使用它的整段得分以及无犬声标注录音的报警负担评价候选方案。

```sh
python "$V11/ced11.py" room extra cal weak --sources time --assets "$ASSETS" --device "$DEVICE"
python "$V11/ced11.py" strong valid --sources time crops --assets "$ASSETS" --device "$DEVICE"
python "$V12/prompts12.py" --assets "$ASSETS"
python "$V12/representation12.py" strong valid room cal --keys as12 cp12 mel12 de12 --assets "$ASSETS" --device "$DEVICE"
python "$V12/flex12.py" strong valid room cal weak --key flex12 --assets "$ASSETS" --device "$DEVICE"
python "$V12/isolate12.py" strong valid room cal weak --keys atst --device "$DEVICE"
```

3. 训练分类器、边界模型和时间序列网络。下列命令包括使用 V11 模块追加的对照模型。V11 目录已含这些模型和相应开发缓存时，可跳过重复训练。

```sh
python -c 'from apply11 import features; from learning import fit; [features(s, ["ced"]) for s in ("strong","valid")]; fit(dict(parts=["strong"],name="enhanced_strong",cols=["basic","compact","additional","ced"],mode="broad",dev="valid"))'
python "$V11/dense11.py" strong embed --device "$DEVICE"
python -c 'import os; from dense11 import fit,config; fit(dict(config("strong","complete"),batch=48),os.environ["DEVICE"])'
python "$V11/sequence11.py" strong embed all
python "$V12/linear12.py"
python "$V12/linear12.py" --animals
python -c 'from fit12 import cases,fit; [fit(c) for c in cases().values()]'
python "$V12/join12.py" room strong
python "$V12/shift12.py" room strong
python "$V12/flexstats12.py" cal valid room strong
python "$V12/cropsfit12.py" atst room strong
python "$V12/tempo12.py" strong t12_full cp12 as12 atst passt mel12 tags --epochs 19 --device "$DEVICE"
python "$V12/tempo12.py" strong t12_cp cp12 mel12 tags --epochs 19 --device "$DEVICE"
python "$V12/tempo12.py" strong t12_as as12 tags --epochs 25 --device "$DEVICE"
python "$V12/tempo12.py" strong t12_de de12 cp12 as12 tags --epochs 17 --device "$DEVICE"
python "$V12/recur12.py" strong bis12_full as12 cp12 de12 atst passt mel12 tags --epochs 17 --device "$DEVICE"
python "$V12/pseudo12.py" --device "$DEVICE"
python "$V12/unified12.py"
```

4. 对家庭数据按录音、对犬声数据按频道分组选择规则。家庭主模型的选择分数综合逐窗较低项和 F1、弱标注整段 F1、召回不足及无犬声录音上的误报窗数。增加文字查询和裁剪证据后这一分数从 0.94425 降到 0.94157。犬声组选择分数相差 0.00055 以内时优先用成员更少的组合。相关结果保存在 [factor12](results/factor12.json)、[homeplus12](results/homeplus12.json)、[voice12](results/voice12.json)。其余对照在正式冻结后继续进行，不回改已锁定的组合。

```sh
python "$V12/devscore12.py" --plus
python "$V12/factor12.py"
python -c 'from factor12 import evaluate,FILE,TIME; evaluate("homeplus12",FILE+["s12_flex"],TIME+["w12_flex","w12_cut_atst","w12_small_atst"])'
python "$V12/select12.py" voice12 temporal pseudo stateful prompt crop
python "$V12/seal12.py" freeze --factor factor12 --vote voice12
python "$V12/seal12.py" predict --device "$DEVICE" --assets "$ASSETS"
python "$V12/grade12.py" --v6 "$V6" --v10 "$V10"
python "$V12/replay12.py"
```

归档中的 independent12、reserve12、distractors12 用于准备后续研究的音频。外部保留集不参与 V12 选型，额外背景干扰数据不参与 V12 训练。复训的随机性、设备和数据来源的可用性都可能影响结果。复算已发布的判定表无需下载音频。
