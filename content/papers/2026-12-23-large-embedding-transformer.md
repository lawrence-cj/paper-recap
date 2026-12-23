---
title: "An Exploration of Large Embedding Transformers"
paper_url: "https://sihanxu.me/large-embedding-transformer/zh.html"
authors: "Sihan Xu et al."
venue: "作者网站（2026 年 12 月）"
published: "2026"
read_date: "2026-12-23"
read_at: "2026-12-23T14:40:10+08:00"
status: "已读"
tags: ["Language Models", "Autoregressive Generation", "Diffusion Models"]
search_terms: ["LeT", "MixtureHead", "RAE", "Transfusion"]
one_liner: "LeT 用同一组方向给下一词和同位置的干净图像特征打分，生成图像时再用单独训练的读出头还原连续特征。"
---

## 研究问题

一句话可能有多种合理续写。直接回归一个向量，容易把多个答案平均掉。能否保留多种可能，同时让文本和图像共用一个训练目标？

## 核心方法

**第一阶段，学方向分布。** 以一张红车照片和文字「红车」为例，假设两个字各占一个 token。

![文本向后看一个 token，图像取同坐标干净特征，两者共用方向混合似然](media/large-embedding-transformer/targets.png "图 1　监督目标对照。Paper Recap 根据作者原文与公开代码自绘，CC BY 4.0。")

- 文本读到「红」时，主干输出 $h_i$，目标是下一词「车」的输入词向量 $y_i=\mathrm{sg}(E[w_{i+1}])$。
- 图像在坐标 $p$ 输出 $h_p$，目标是同坐标干净 RAE latent 的投影 $y_p=\mathrm{sg}(P(z_0)_p)$。车轮区域无需匹配「车」字，也不用找另一个 patch。

$\mathrm{sg}$ 截断目标分支的梯度。输入词表 $E$ 和 MixtureHead 是两套参数。后者随机初始化，图文共享 $K=32{,}000$ 个可学习的单位方向 $\mu_k$。只在有监督的位置各算一次下式，再取平均。

$$
q_k(h)=\operatorname{softmax}_k(c_k+\mu_k^\top h),\qquad
f_k(y)=\exp\!\left[\kappa\left(\mu_k^\top\frac{y}{\lVert y\rVert_2}-1\right)\right]
$$

$$
\ell(h,y)=-\log\sum_{k=1}^{K}q_k(h)f_k(y)
$$

$h$ 决定每个方向分到多少概率，$c_k$ 是可学习偏置。$y$ 决定吻合度 $f_k$，方向完全一致时为 1，$\kappa$ 越大，偏离时下降越快。多个接近目标的方向都能贡献概率。求和发生在方向维度，没有计算 $h$ 与 $y$ 的均方误差。

**第二阶段，学会还原图像。** 冻结 LeT 主干，用带噪特征 $x_t$、时间 $t$ 和主干提供的上下文训练 readout，输出干净 RAE latent $\hat x_0$。按[训练代码](https://github.com/SihanXU/let/blob/main/train_readout.py)，令 $v_t(u)=(x_t-u)/\max(t,0.05)$，完整输出和辅助输出各算一项速度误差，再相加。

$$
\mathcal L_{\mathrm{read}}=\sum_{a\in\{\mathrm{full},\mathrm{base}\}}
\mathbb E\left[\lVert v_t(\hat x_0^a)-v_t(x_0)\rVert_2^2\right]
$$

采样时，图像每更新一步，LeT 都要根据当前带噪图像重新计算上下文。最后由 RAE 解码器还原像素。COCO 的 guidance 实验用 250 步，ImageNet 实验用 100 步。

## 关键发现

验证集文本交叉熵（CE，nats）越低越好。下表的增量均相对各自的纯文本基线。

| 实验 | 常规方法 | LeT |
| --- | --- | --- |
| 340M，纯文本 3,000 步 | 下一词 3.38 | 混合似然 3.41 |
| 340M，同一批 15B token | 下一词 2.669 | 2.687 |
| 加图像后的 CE 增量 | Transfusion +0.13 | +0.07 |
| 图文训练后的文本 CE | Transfusion 2.798 | 2.802 |

短训时，余弦回归即使截断目标梯度，CE 仍达 5.73。混合似然接近下一词预测。加入图像后，LeT 的退化更小，但起点稍差，最终只差 0.004。

## 我的提问

### Q1：32,000 个方向就是 32,000 个词吗？

[模型代码](https://github.com/SihanXU/let/blob/main/let/modeling_let.py)按最近方向构造文本读出，允许多个词落到同一方向。即使某个方向没有成为任何词的最近邻，它仍可能参与混合打分。

## 局限与疑问

未见更小 $K$ 的消融，无法判断需要多少方向。「软监督减少图文梯度冲突」是解释退化差异的假设，表中的 CE 没有直接测量梯度冲突。

## 我的判断

最值得复查的是短训对照。固定模型和步数后，能否表达多个候选，比单独截断目标梯度更能解释这组结果。

## 下次只看这些

1. 文本取下一词，图像取同坐标。每个位置用预测概率加权目标吻合度。
2. 混合似然训练主干，速度误差训练图像读出头。

**未验证的迁移设想。** 普通 VAE 视频扩散保留流匹配（FM），固定干净特征的投影以避免目标漂移。在相同预算下比较仅用 FM，以及分别加上直接对齐 VAE 特征、通过冻结随机表对齐、通过冻结语言表对齐三种损失。随机表可检验收益是否来自语言表本身。缺少视觉与语言之间的语义锚点时，使用词表并不能说明模型知道某块画面对应哪个词。
