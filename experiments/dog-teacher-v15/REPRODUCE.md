# V15 离线复算与训练

## 直接核对原始决策

让 dog-teacher-v14 和 dog-teacher-v15 保持相邻。在本目录执行 `python3 replay15.py`。脚本用标准库逐行核对 1,903 个窗口所属录音、相对位置、参考值和原决策，重算两套结果并检查改变的判断。开发表用于检验计数，本目录未发布即用的推理模型。

## 重新训练

使用 Python 3.11 和 [依赖版本](requirements.txt)。先按 [V14](../dog-teacher-v14/REPRODUCE.md) 准备缓存、掩码、开发分区预测及模型资源。再将本目录排在 PYTHONPATH 首位，Bash 变量 J 为 V15 训练副本绝对路径。备份存档，使用空的 models 和 results 目录。工作区保持不变。

如需动物声学对照，请检查并安装 [Perch 的 PyTorch 移植](https://github.com/matijama/perch-v2-pytorch/tree/70830fb6770a72f582689cbf0fd9174f319ccbed)，本次从该提交导入 perchv2_pytorch。[权重](https://huggingface.co/matijama/perch-v2-pytorch)固定在 assets15.py 和 bio15.py 所校验的版本，按原始许可使用。权重获取脚本不运行远程实现。

```sh
python "$J/assets15.py"
python "$J/multiview15.py" valid strong --styles center faster tile slower gain islands --device mps
python "$J/fit15.py" b15_plain b15_center b15_double b15_mix b15_add b15_detail b15_salient b15_total
python "$J/fit15.py" b15_one_raw b15_one_center b15_one_double b15_one_all
python "$J/bio15.py" valid strong cal room weak animal extra --device mps --verify
python "$J/svm15.py" b15_sv_atst v15_sv_atst b15_sv_passt v15_sv_passt b15_sv_perch v15_sv_perch
python "$J/svm15.py" s15_sv_perch w15_sv_perch s15_plus_sv_perch s15_plus_sv_perch_cat
python "$J/gated15.py" positions15 raw center mean positions linear speech
python "$J/gated15.py" natural15 speech perch positions averages
python "$J/gated15.py" addgate15 augmented features speech
python "$J/gated15.py" ttagate15 speech altered augmented
python "$J/record15.py"
```

家庭结果复用 V14 的分组和校准逻辑，输出单独存放。在同一工作目录运行以下代码。

```python
import aggregate14 as ag
from multiview15 import RES

ag.RES = RES
scene = ["s15_sv_perch"]
local = ["w15_sv_perch"]
ag.compare("perchgate15", [], ["full"], scene, local)
scene += ["s15_plus_sv_perch", "s15_plus_sv_perch_cat"]
ag.compare("wildgate15", [], ["full"], scene, local)
```

新训练不保证重现每次浮点运算。不同数据版本、分区次序或硬件产生的新结果应保留独立记录。
