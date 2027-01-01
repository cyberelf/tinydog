# V107 何时允许下一次通知

[V106](../dog-teacher-v106/) 发现有些犬声已超过门槛，上一次通知仍在生效，导致没有新报警。这里保持参考标注和真实分阵完全不变，只改变系统多久允许再次报警。参考分阵始终要求至少 1.5 秒的安静间隔。分数和各折门槛沿用 V104。

|系统要求的连续未检出时间|犬声命中 / 未配对报警|家庭 587 条|家庭 666 条|
|---|---:|---:|---:|
|0.4 秒|106 / 60|30 / 90|58 / 74|
|1 秒|103 / 54|30 / 90|57 / 73|
|1.5 秒|102 / 52|30 / 89|57 / 72|
|3 秒|94 / 48|30 / 88|56 / 71|

[V104 初版犬声](results/first104_valid.json)缩短至 0.4 秒可多抓到 4 阵，同时多出 8 次未配对报警。两组家庭开发录音的收益更少。[家庭 587 条](results/firsthome104_cal.json) · [家庭 666 条](results/firsthome104_anonymous72.json)

还测试了在报警前需要一次更强的信号或连续两次检出、由活动分数维持旧通知、用较低门槛延长旧通知等方案。每套分数共对比 28 种策略。所有条件只使用已经听到的声音。未用本轮对比改动 V102 的主评分。

## 复核

`python3 check107.py` 用标准库校验 168 项计数与 V104 参考。重做回放时，`--test` 另外生成 7,040 个短例，逐个比较按时间顺序执行的状态机和批量算法。

```sh
python "$X107/rearm107.py" first104 voice_early --parts valid --test
python "$X107/rearm107.py" firsthome104 room_early --parts cal anonymous72
python "$X107/rearm107.py" voice104 average --parts valid
python "$X107/rearm107.py" room104 average --parts cal anonymous72
```
