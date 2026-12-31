# V22 犬声预训练模型能否改善逐窗定位

在犬声开发集上，加入 Dog2vec 高层特征后，多找回 1 个窗口，同时多误报 1 个。家庭开发集出现更多漏报。保留 [V20](../dog-teacher-v20/) 和 [V14](../dog-teacher-v14/) 作为后续对照。

|开发数据与方案|命中|误报|漏报|
|---|---:|---:|---:|
|犬声，V20|857|54|51|
|犬声，另加第 10 至 12 层的录音和窗口分数|858|55|50|
|犬声，另加四个时序网络|856|55|52|
|家庭，V14|740|114|111|
|家庭，仅加三组整段分数|723|114|128|
|家庭，另加三个时序网络|738|114|113|

均为 1 秒窗、每 0.5 秒一次，按原始时间标签计分。犬声 200 条录音按频道分折，家庭 587 条录音按关联组分折。历史测试集未重测。见[犬声对照](results/densevoice22.json)、[家庭对照](results/densehome22.json)和[配对重抽样](results/intervals22.json)。

## 做了哪些对照

使用 [Dog2vec 论文](https://www.isca-archive.org/interspeech_2025/li25o_interspeech.pdf)所述的自监督表示和 [Zenodo 检查点](https://zenodo.org/records/15494042)，另见[作者仓库](https://github.com/fispresent/dog2vec)。预训练材料的来源与下游数据可能有关联，无法凭模型权重逐条排除。这一实验不提供全新来源的独立测试证据。

[提取脚本](dog22.py)按有效音长处理填充，分别平均第 2 至 4、6 至 8、10 至 12 层。第一组实验冻结表示，分别学习整段和逐窗判断。第二组加入时序网络，比较单独的犬声表示、与环境声和谱特征的组合以及通用表示。每个方案复用相同的开发分折和计分方式。犬声另存[不加 V20 的结果](results/denseplain22.json)。

## 复算与训练

在本目录运行 `python3 ../dog-teacher-v16/paired16.py .` 复核匿名逐窗结果。训练接续 [V21](../dog-teacher-v21/) 工作区，将独立训练副本 `Z` 加到 `PYTHONPATH` 最前，在已有声学特征和分组的工作区运行 Bash。模型保存在本地。CPU 路径可将 `mps` 改为 `cpu`，浮点误差可能改变个别决策。

```sh
mkdir -p "$Z"/{models,results}
python "$Z/assets22.py"
python "$Z/dog22.py" --device mps --test valid strong cal room weak
python "$Z/probe22.py" valid cal
python "$Z/check22.py" valid probesvoice22 --metric
python "$Z/check22.py" cal probeshome22
python "$Z/dense22.py" b22_{pair,dog,dual,raw} --device cpu
python "$Z/dense22.py" w22_{pair,dog,dual} --device mps
python "$Z/check22.py" valid densevoice22 b22_{pair,dog,dual,raw} --metric
python "$Z/check22.py" valid denseplain22 b22_{pair,dog,dual,raw}
python "$Z/check22.py" cal densehome22 w22_{pair,dog,dual}
python "$Z/record22.py"
```
