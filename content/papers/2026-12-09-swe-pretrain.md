---
title: "SWE-PreTrain: Solving SWE-bench Tasks with a 22.8M Model"
paper_url: "https://wenhaochai.com/blogs/swe-pretrain.html"
authors: "Wenhao Chai"
venue: "研究博客"
published: "2026"
read_date: "2026-12-09"
read_at: "2026-12-09T14:46:09+08:00"
status: "已读"
tags: ["Language Models", "Efficient Attention", "Evaluation"]
one_liner: "在预测编程智能体工具参数的实验里，短卷积在六种架构上都有收益，AttnRes 在两个架构上收益最大；统一替换层后，多数线性注意力与 softmax 的差距缩小。"
---

## 研究问题

在相同数据、相近参数量下，哪些架构部件能让小语言模型更准确地预测编程智能体会写下的命令和代码编辑？12 月 8 日的帖子报告 13 个架构、约 100 个检查点；12 月 9 日的实验表覆盖 14 个架构。[X 原帖](https://x.com/wenhaocha1/status/2130298203522449767) · [作者原图](https://pbs.twimg.com/media/HZBU9olbgAArqPm?format=jpg&name=orig) · [更新后的实验表](https://wenhaochai.com/exps/swe-pretrain.html#arch-decomp-all)

## 核心方法

每个架构都从头训练完整版本和去掉一个部件的版本。省下的参数补给前馈层。各版本使用同一训练器、32K 上下文和约 26 亿个训练 token，训练 4,959 步，非嵌入参数约 22.8M。共享层多执行几遍仍会增加计算量。[训练设置](https://wenhaochai.com/exps/swe-pretrain.html#arch)

在 495 条留出会话上，模型读到调用工具前的上下文。评分器只累计真实工具参数的负对数概率（以 2 为底），除以这些参数的 UTF-8 总字节数，得到 Dev AgenticBPB，越低越好。工具返回值只作为上下文。[评分规则](https://wenhaochai.com/exps/swe-pretrain.html#metric)

图中每个架构贡献一个差值：$\Delta=\mathrm{BPB}_{\text{去掉部件}}-\mathrm{BPB}_{\text{完整重跑}}$。正值表示保留部件有益。以 AttnRes 为例，Inkling 2 的差值约为 $0.19023-0.17640=0.01383$，Kimi K3 为 $0.01305$。两个点等权平均得到 $0.01344$，原图显示为 **+0.0134**。[作者作图数据](https://wenhaochai.com/assets/swe-pretrain/data/arch_decomp.json)

## 关键发现

- **短卷积的证据覆盖最广。** 六个架构全部受益，平均 +0.0073，范围为 +0.0044 到 +0.0110。AttnRes 的平均收益更大（+0.0134），只测了两个架构。共享权重循环也在两个架构上受益（平均 +0.0100），其中包含额外计算的贡献。更新表列入了原图未画的 YaRN（+0.0101），排在 AttnRes 和循环之间。
- **MLA 的负面结果重复出现，Lightning 的单次降幅更大。** MLA 在四个架构上都落到噪声带下方，均值 −0.0223。Lightning Attention 只在 Ring-2.5 上测过，为 −0.0430。更新表把它并入六架构的线性注意力一行，整行均值 −0.0053，其余五个点平均约 +0.0023。[逐架构明细](https://wenhaochai.com/exps/swe-pretrain.html#arch-decomp-all)

## 我的提问

### Q1：为什么作者重做了线性注意力的对照？

最早，每种架构都换回自家的 softmax 层，部分架构还同时改变了位置编码。以 Kimi K3 为例，第一次替换后 BPB 恶化约 0.0272，这个差值混合了两处改动。后来作者统一替换用的 softmax 层，并保留位置编码，替换版反而好约 0.0027，落在噪声带内。Gated DeltaNet 在另外三个架构上相对 softmax 平均好约 0.0025。这些结果不能直接给 Gated DeltaNet 和 Kimi Delta Attention 排名，因为两者用的骨干不同。[作者对重跑的解释](https://wenhaochai.com/blogs/swe-pretrain.html#fig-decomp)

## 局限与疑问

图中灰带为 ±0.0042 BPB，作者标作两个标准误，未在图注中给出逐组件的置信区间。工具参数更容易预测，也不等于能多修几道题：在作者另一组实验中，两个检查点的 BPB 分别为 0.1061 和 0.1046，但每题采样五次后，同一组 91 道题平均每轮分别解出 7.2 和 14.0 道。[真实修题对照](https://wenhaochai.com/exps/swe-pretrain.html#fig-verified-k5)

## 我的判断

若要挑一个部件在新骨干上复验，优先看短卷积：六种背景下方向一致。若目标是选出某种线性注意力，则要固定骨干、位置编码和计算预算，再比较候选层。

## 下次只看这些

1. [原图与实验表](https://wenhaochai.com/exps/swe-pretrain.html#arch-decomp-all)：先看每行有几个架构、方向是否一致，再看平均值。
2. [线性注意力重跑说明](https://wenhaochai.com/blogs/swe-pretrain.html#fig-decomp)：替换层是否同时改变位置编码，会改变结论。
