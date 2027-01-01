# V69 先分离可能的犬吠

使用 [AudioSep](https://github.com/Audio-AGI/AudioSep/tree/944583f18b84589dc965de3ad77525c945334252) 和[固定版本权重](https://huggingface.co/spaces/Audio-AGI/AudioSep/tree/0807a713283035d8b0d0628f1b8e3d6580459f7b/checkpoint)。用犬吠提示词分离音轨，再比较原声、分离声、剩余声音及其差异。[实现对照](results/parity69.json)检查分离掩码和还原波形。公开仓库不含模型或声音。

[犬声开发集](results/b69.json)按原来的一秒窗、半秒步长计分。原组合命中 857 窗，误报 54 窗，漏报 51 窗。`joint` 为 854、59、54，未带来提升。分离使用完整片段，无法用这些数字估计实时延迟。

家庭树模型已训练。弱标注样本的分离进度保存至 896/1,213 个音频块。家庭组合、成对复核和区间估计均未完成。保留 [提取](encode69.py) 和 [训练与复核](fit69.py) 两个入口。
