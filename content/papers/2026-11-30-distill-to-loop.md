---
title: "Distill to Loop: Turning Pretrained Diffusion Transformers into Looped Models with Adjustable Depth"
paper_url: "https://arxiv.org/abs/2611.31977"
authors: "Chenru Wang, Shengwei An"
venue: "arXiv"
published: "2026"
read_date: "2026-11-30"
read_at: "2026-11-30T13:17:45+08:00"
status: "已读"
tags: ["Diffusion Models", "Knowledge Distillation", "Inference Acceleration"]
search_terms: ["Dooop", "looped DiT", "SD3-medium", "可调深度", "stop-gradient", "loop guidance", "MeanFlow", "两轮循环训练", "JVP"]
one_liner: "Dooop 把 SD3 的中间 20 层换成 5 个反复使用的 blocks，让每轮输出修正一部分教师预测误差；推理时这 5 个 blocks 跑两轮，就能以约 58% 的计算量达到接近教师的四项平均成绩。"
---

## 研究问题

生成一张图时，扩散模型已经要反复调用 DiT。Dooop 再向里改一层：保留外层去噪步数，让每次调用 DiT 更便宜。已有 Looped-DiT 等工作从头训练共享权重的模型；这里从预训练教师抽取 blocks 初始化学生，再蒸馏教师的输出。

## 核心方法

**看一次训练前向。** 给冻结的教师和学生同一份带噪 latent $x_t$、噪声时间 $t$ 和文字条件 $c$。教师跑一次，得到这个位置的 velocity $T$。SD3 学生的 $P$ 是开头 2 个 blocks，$R$ 是共享的 5 个 blocks，$Q$ 是最后 2 个 blocks 加输出层。第 $k$ 轮的隐藏状态 $h_k$ 接着送入下一轮 $R$，同时经过 $Q$ 读出一份 velocity $v_k$。每一轮都与同一个教师答案有关。

![Dooop 的教师和学生结构、每轮隐藏状态、共享输出模块与停止梯度的监督分支](media/distill-to-loop/training-pipeline.webp "论文 Figure 2。Chenru Wang、Shengwei An，Distill to Loop，CC BY-SA 4.0。原图转为无损 WebP。")

图 (c) 中横向实线传递隐藏状态，向下经过 $Q$ 的分支读出预测。虚线从上一轮的预测指向本轮的训练目标。[原图](https://arxiv.org/html/2611.31977v1#S3.F2) · [配图许可](https://creativecommons.org/licenses/by-sa/4.0/)

**每轮学什么？** 把一次前向的深度记作 $s\in[0,1]$。从 $s_{k-1}$ 走到 $s_k$，本轮占剩余深度的比例是 $a_k$。作者让学生从上一轮的实际预测出发，修正同样比例的剩余误差。记 $u=\operatorname{sg}(v_{k-1})$，本轮的目标和损失为

$$
a_k=\frac{s_k-s_{k-1}}{1-s_{k-1}},\qquad y_k=u+a_k(T-u),\qquad L_k=\lVert v_k-y_k\rVert^2 .
$$

例如教师预测是 10，学生走到一半时实际预测是 6。下一轮从 $s=0.5$ 走到 $0.75$，走完剩余深度的一半，目标就是 8。最后走到 $s=1$ 时目标就是 10。训练对各轮 $L_k$ 取平均，再加 $0.1\lVert v_0-T\rVert^2$ 监督起点。SD3 训练用 4 轮，每个样本随机取 3 个中间深度并排序。批次中三分之二取自真实图像加噪，其余来自教师和学生引导的采样轨迹。两类输入的终点监督都取教师在该输入上的无引导预测。[§4.1，算法 1](https://arxiv.org/html/2611.31977v1#S4.SS1)

## 关键发现

SD3-medium 从 2.03B 压到 0.756B 参数。下表取论文表 1 的纯蒸馏结果，外层都用 28 个采样步。四项均值先将各指标分别除以教师成绩，再平均；计算量沿用论文口径，不计 CFG 的额外开销。

| 每步用哪个模型 | TFLOPs/图 | GenEval | 四项归一化均值 |
|---|---:|---:|---:|
| 原教师 | 50.5 | 0.648 | 100.0 |
| 学生，2 轮 | 29.4 | 0.661 | 100.7 |
| 学生，4 轮 | 50.5 | 0.659 | 100.7 |
| 学生，16 轮 | 177.0 | 0.633 | 97.6 |

在另一个四步 CDM 教师实验里，作者用同一次前向的第 2 轮作弱预测，把第 4 轮预测沿二者差值再推远一点。只需额外运行一次 $Q$，四项均值从 88.2 升至 99.2，计算量从 7.21 升至 7.79 TFLOPs/图。[表 1、表 4](https://arxiv.org/html/2611.31977v1#S5)

## 我的提问

### Q1：stop-gradient 究竟停在哪里？

只停目标里的上一轮预测 $u$。算目标时用它的数值，反向传播时把它当作常数，这样当前 loss 只能通过预测分支去拟合目标。隐藏状态 $h_{k-1}\to h_k$ 的连接仍传梯度，前面的计算仍能从当前轮学习。

### Q2：为什么不让每一轮都直接预测教师？

这是一个很自然的对照：保持网络和训练设置相同，只把每一轮的 $a_k$ 都设成 1。作者选渐进目标，是希望在各轮都拟合准确时，输出随深度从 $v_0$ 线性走到 $T$；如果某轮有偏差，下一轮会根据实际预测重算目标。v1 的消融验证了教师初始化和整套蒸馏的收益，但没有单独报告这个直接监督的对照。[§4.1、§5.5](https://arxiv.org/html/2611.31977v1#S5.SS5)

### Q3：推理时只需指定循环次数吗？

默认先选 $K$。在每个外层去噪步内，学生固定 $x_t,t,c$，均匀走完深度 0 到 1。标准 Euler 更新为

$$
s_k=k/K,\qquad h_k=h_{k-1}+\frac{1}{K}\bigl(R(h_{k-1};s_k,t,c)-h_{k-1}\bigr).
$$

$1/K$ 控制隐藏状态的更新幅度，训练目标里的 $a_k$ 到这里就用完了。单独跑 2 轮会到 $s=1$，把 4 轮前向截在第 2 轮则只到 $s=0.5$。附录还试了根据当前去噪步末轮的特征变化来选下一步的 $K$，从 1 到 4 轮中选，实测平均 2.53 轮。[附录 C.3](https://arxiv.org/html/2611.31977v1#A3.SS3)

## 局限与疑问

外层多走一步，会更新图像 latent；内层多跑一轮，只会改变同一 latent 上算出的去噪方向。表 2 扫过多种步数与求解器，但针对主表约 29 TFLOPs 的结果，仍缺一个直观对照：学生走 28 个外层步、每步内循环 2 次，对比完整教师走约 16 个外层步。16 是按主表 FLOPs 折算的预算，论文没有报告这组教师成绩。实际延迟也需要单独测量。[表 2](https://arxiv.org/html/2611.31977v1#S5)

## 我的判断

我看重的是同一套小模型可以按预算选深度。SD3 的结果支持在保留 28 个采样步时选 2 轮。对“渐进监督本身值多少”和“有限算力分给内层还是外层”这两个问题，我会保留判断。

### 我的构想：用两轮共享 DiT 学一个 MeanFlow 区间（待验证）

从普通预训练 DiT 初始化，让中间一组 blocks 共享权重，直接用 MeanFlow 目标训练，无需预训练的 MeanFlow 教师。对每个样本固定整步的起点 $t$ 和终点 $r$，在中间取 $t>m>r$。我想让第一轮走到 $m$，第二轮带着预测的 latent 和第一轮的隐藏状态继续走到 $r$。以下是训练设想，尚未做实验。

**第一轮，监督第一段。** 用真实样本 $x$ 和噪声 $\epsilon$ 组成 $x_t=(1-t)x+t\epsilon$，已知这条训练插值的速度 $v=\epsilon-x$。第一轮从 $x_t$ 预测 $t\to m$ 的平均速度 $u_1$，由此得到第二轮的输入 $\hat x_m=x_t-(t-m)u_1$。

$$
L_1=\operatorname{MSE}\bigl(u_1,\operatorname{sg}[v-(t-m)D_tu_1]\bigr).
$$

**第二轮，走完第二段，用全程监督。** 同一组 blocks 读入 $\hat x_m$ 和第一轮的隐藏状态，预测 $m\to r$ 的平均速度 $u_2$。把两段位移加起来，再除以总时长，就得到全程平均速度 $\bar u$。

$$
\bar u=\frac{(t-m)u_1+(m-r)u_2}{t-r},\qquad
L_2=\operatorname{MSE}\bigl(\bar u,\operatorname{sg}[v-(t-r)D_t\bar u]\bigr).
$$

第一版取 $L=L_1+L_2$。$L_2$ 在原始输入 $x_t$ 上监督两轮合成的位移，因此无需为预测出来的 $\hat x_m$ 单独找速度标签。求方向导数 $D_t$ 时固定 $m,r$，让 $t$ 变化、$x_t$ 沿 $v$ 变化；计算 $D_t\bar u$ 时要经过两轮间传递的 latent 和隐藏状态。构造好右侧目标后，再用 $\operatorname{sg}$ 停止目标端的反向传播。[MeanFlow 原始训练目标](https://arxiv.org/html/2505.13447v1#S4.SS1)

**要验证的问题。** 相关的 LoopDiT 实验已用 MeanFlow 直接训练过共享 blocks。我想比较的是，在相同推理计算量下，两轮都看同一对 $(t,r)$、只传隐藏状态、最后预测一次全程平均速度，与上面显式经过 $\hat x_m$ 的方案，哪一种生成质量更好？[LoopDiT 实验记录](https://wenhaochai.com/exps/loopdit.html)

## 下次只看这些

1. 图 2(c) 横向传 $h_k$，向下读 $v_k$，虚线只构造目标。
2. $a_k$ 分配训练时剩余的预测误差；$1/K$ 控制均匀网格上每轮隐藏状态走多远。
3. 判断效率时，把模型参数量、内循环深度和外层采样步数分开，再按相同总计算量比较。
