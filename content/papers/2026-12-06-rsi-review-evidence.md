---
title: "How Close Is Recursive Self-Improvement? A Review of the Evidence"
paper_url: "https://forecastingresearch.org/research/recursive-self-improvement"
authors: "Simas Kučinskas, Nick Merrill, Josh Rosenberg"
venue: "FRI 工作论文 v2"
published: "2026"
read_date: "2026-12-06"
read_at: "2026-12-06T18:30:00+08:00"
status: "已读"
tags: ["Agentic Systems", "Research Workflow", "Evaluation"]
search_terms: ["recursive self-improvement", "RSI", "ECI", "Epoch Capabilities Index", "fast year", "AL0-AL5", "METR", "AI R&D acceleration", "Forecasting Research Institute", "PostTrainBench"]
one_liner: "FRI 的证据综述：到 2026 年 11 月，AI 是很强的研究助手但研究判断仍主要靠人，公开能力曲线大致匀速、还没出现 30 点的“快年”，不过实验室内部数据显示 AI 研发已被加速约 1.4 到 2 倍。"
---

## 研究问题

原文：Forecasting Research Institute（FRI）工作论文，作者 Simas Kučinskas、Nick Merrill、Josh Rosenberg。第 2 版发表于 2026-11-24，**资料截止日期 2026-11-20**。
原文：[Recursive self-improvement 网页版](https://forecastingresearch.org/research/recursive-self-improvement)。我读了网页全文，没有读 PDF。

这是一篇证据综述，不是新实验。它的判断是：到 2026 年 11 月，AI 已经是很强的研究助手，但研究判断主要还是人在做。公开数据里，能力提升大致匀速，还没有出现自我加速。不过实验室内部数据显示，AI 研发已经被加速约 1.4 到 2 倍。

作者没有直接预测 RSI 何时到来，而是提出一个能用公开数据检验的问题：会不会出现一个"快年"。

**RSI（recursive self-improvement）**：AI 改进自己，改进后的 AI 再改进下一代。作者引用 Anthropic 的说法：RSI 是"能完全自主设计和开发自己后继者的 AI 系统"。作者认为自动化可以只是部分的，不必完全自动化也可能出现加速。

**ECI（Epoch Capabilities Index）**：Epoch 做的综合能力分数，把模型在多个基准上的成绩合成一个数。目前公开前沿最高是 174（GPT-6.2 Astra）。

**快年（fast year）**：任意连续 12 个月内，公开最强模型的 ECI 上涨 30 点或以上，约是 2024 年 9 月以来速度的两倍。此前前沿每年约涨 6 点，推理模型出现后约 14 点。已出现的最大 12 个月涨幅约 23 点，还没到 30，所以还没出现过快年。作者自己承认，快年不等于 RSI：涨得快可能只是算力暴涨；遇到瓶颈时，没有快年也可能已有 RSI；ECI 也只看公开模型。

**AL0–AL5**：Denain、Kwon、Ho（2026）提出的 AI 自主程度量表，Anthropic 用它给内部 R&D 任务评级。论文只给出这几级的描述：AL0 是没有 AI 参与；AL3 是 AI "collaborates"（协作）；AL4 是 AI "leads"（主导）；AL5 是 "AI operates fully autonomously, with no human in the loop"（完全自主，没有人参与）。AL1、AL2 论文没有写定义，需要看原论文。

## 核心方法

这是一篇证据综述，没有新实验。先看人类判断在 AI 研发中的作用：

- Anthropic 自己说，Claude 在选择研究和工程目标时做判断方面仍有明显差距，也不预期能在没有人监督和理解的情况下，让 Claude 自主设计下一代前沿模型。
- OpenAI 的核心贡献者称，GPT-6 Astra 背后最重要的想法来自人。
- Google DeepMind：生产代码超过 75% 由 AI 写，但完全委托给 AI（没有多轮人工引导）的 PR 只占 11.9%。
- 25 位研究者访谈里，16 位对正反馈循环持怀疑态度，认为还缺记忆、创造力和分辨假设真伪的能力。
- Anthropic 数据：Claude 在 26% 的模型研发任务上达到 AL4+（2026 年 8 月，2 月时不到 1%），AL3+ 超过 90%，但 AL5 目前是 0%。

## 关键发现

**公开能力曲线**：ECI 自 2024 年 9 月以来大致线性，作者认为这"没有显示出今天已经在自我加速"。

**实验室内部**
- METR 对 Anthropic 的评估（2026-11-05）：Anthropic 在定义清楚的任务上提升模型能力的速度，约是 2024 年 3 月到 2025 年 10 月的 2 倍，合理范围 1.3 到 3 倍。AECI 加速估计 1.9 倍（95% 区间 1.5–2.8 倍），约 80% 归因于 AI。所有开发者前沿模型合起来是 1.4 倍。METR 说 Anthropic 隐去了大部分它认为最有信息量的证据。
- OpenAI：实验速度达到 2025 年水平的 1.68 倍，但同期算力也在增长。每位研究员每天的 agent 工作日从约 0.5（2026 年 5 月）升到 5.7（10 月）。
- Anthropic 员工自评产出约 4 倍，后来的非正式调查约 12 倍，METR 称这只是"非常松散的证据"。

**任务时长**：METR 的 50% 时间跨度（模型有一半把握完成的任务长度），按 OpenAI 数据约 2.2 小时，约每 3.8 个月翻一番。

**公开 AI 研发基准**：PostTrainBench 上 Fable 5.2 得 44.6，人类基线 48.4，还没追上。CRUX 2 的整篇论文评分只有 2 分和 1 分（Reject 和 Strong Reject）。InnovationEval 上 agent 只复现了 2% 到 15% 的收益。

### 预测方法（与上面的经验数据分开）

这些概率都在回答同一个问题：某个日期之前会不会出现快年。

**趋势外推**：用 ECI 历史曲线外推，快年概率 2027 年底 12%，2030 年底 38%。

**LLM 集成预测**：让四个前沿模型（GPT-6.2 Astra、Fable 5.2、Gemini 4 Carbon、Opus 5.5）各自回答，每个模型联网和不联网各答一次，取中位数后平均。
- 快年概率：2027 年底 35.8%，2030 年底 60.5%，明显高于趋势外推，说明模型们认为未来会比过去更快。
- 四个模型分歧大：2030 年底的预测从 48%（Gemini 4 Carbon）到近 68%（GPT-6.2 Astra）。
- 假设快年发生，76% 认为主要原因是 AI 自动化了 AI 研发。
- 作者明说这些预测"主要用于说明"，并计划后续加入人类预测。

**人类预测，目前很有限**：FRI 内部 11 人调查里，每人给出 2030 年底前出现快年的概率，答案从最低 8% 到最高 75%。另外引用了预测市场（很薄）、FutureSearch 和一批个人公开预测，时间点从 2027 年到 2035 年不等。

LLM 集成和个人公开预测都不是经验证据，不能当作未来的可靠预测。

## 我的提问

待补充。这篇没有整理出我自己的提问；读 PDF（我没有读）后再补。

## 局限与疑问

- 公开基准可能低估内部能力。
- 现有证据多来自定义清楚、容易评分的任务，不一定能迁移到需要判断的工作。
- 1.9 倍里可能有一部分只是 Anthropic 追上行业水平。
- 加速可能部分来自搭建 RL 环境和针对基准的优化，不一定是真正的研究能力。
- 快年不等于 RSI，见上文。
- 核对说明：网页第 5 节之后的细节我是通过摘要读到的，LLM 集成的两个主数字已用原文核对，其余未逐字核对。

## 我的判断

1. **科研 agent 的评测别只看任务完成率。** 有标准答案的任务进步很快，需要判断的部分进步慢。做视频生成研究 agent 时，应分开衡量"把实验跑起来、调通代码"和"选对问题、判断结果是否可信"。
2. **提速要用同一把尺子量。** 固定任务、算力和评价指标，否则容易把算力增长算成 agent 的功劳。
3. **自评的倍数不可靠。** 内部统计"agent 帮了多少忙"，应该用实验速度、可复现的 PR 比例这类可记录的指标。
4. **对视频生成的直接影响有限。** 这篇关注文本和代码类 AI 研发，没有视频扩散的数据，只当作自动化研究 agent 现状的背景。

## 下次只看这些

1. 结论：AI 是强研究助手，判断仍靠人；公开 ECI 曲线匀速，还没出现 30 点的“快年”；实验室内部加速约 1.4 到 2 倍。
2. 快年不等于 RSI；LLM 集成预测（2027 年底 35.8%，2030 年底 60.5%）只用于说明，不是经验证据。
3. 对我们的启发：科研 agent 评测要分开衡量“跑通实验”和“判断结果是否可信”，提速要用同一把尺子量。

## 来源

- 原文：https://forecastingresearch.org/research/recursive-self-improvement
- PDF（未读）：https://forecastingresearch.org/pdf/recursive-self-improvement.pdf
- 自动预测面板：https://rsi.forecastingresearch.org
- METR 对 Anthropic 的评估：https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
