---
title: "The future of science without human understanding"
paper_url: "https://kejunying.com/blog/science-without-human-understanding/"
authors: "Kejun Ying"
venue: "个人博客（随笔）"
published: "2026"
read_date: "2026-12-06"
read_at: "2026-12-06T15:20:00+08:00"
status: "已读"
tags: ["Agentic Systems", "Research Workflow", "Evaluation"]
search_terms: ["human understanding", "lossy compression", "verification", "Lean", "Riemann Hypothesis", "Curry-Howard", "Mathlib", "AlphaFold", "independent verifier", "falsifiable prediction"]
one_liner: "作者主张科学能否前进取决于结果能否被独立验证，而不取决于人能否理解：人类的理解只是对现实的有损压缩，更强的智能可能不需要它，所以要优先建设独立于预测者的验证系统。"
---

## 研究问题

当 AI 做出人看不懂的科学结果时，科学还算数吗？作者的回答是：算，只要结果能被验证。这是一篇随笔（Kejun Ying，2026-11-20），没有实验数据，也没有同行评审。原文：[The future of science without human understanding](https://kejunying.com/blog/science-without-human-understanding/)。

## 核心方法

这不是方法论文，是一条五步论证：

1. **概念、论断、理论都是有损压缩。** 温度代表无数微观状态；「基因 X 在肿瘤中更活跃」只保留了原始记录的一小部分；「DNA→RNA→蛋白」丢掉了逆转录病毒等例外。
2. **人需要压缩，是因为脑容量有限。** 「理解了」的感觉只说明这种压缩适合人脑，不说明丢掉了多少。
3. **容量更大的智能可以直接读原始记录。** 作者引用 Gorard 的思想实验：一个能追踪每个分子的智能，可能永远不会形成「流体」这个概念。例证是 Tu & Chen 的报告：Claude 续写罕见蛋白序列的下一个氨基酸，准确率 54%，序列打乱后降到 9%（作者说明这份报告他自己没有核对）。
4. **我们已经在一块一块地交出理解。** AlphaFold、AlphaMissense、AlphaGenome；Dennett 说的「有能力而无理解」，Humphreys 说的「人类中心困境」。
5. **科学只需要结果通过验证。** 作者给出三个条件：保留完整的实验记录；每个预测都附带能推翻它的结果；验证由独立于预测者的系统执行（数学里是证明检查器，生物里是自动化湿实验室）。他的结论是：建立验证系统是生物学最重要的事。

## 关键发现

文章本身没有实验。下面是我另外查的两件事，用来检验它的主要例子（黎曼猜想）以及「机器验证」到底验证了什么，核查截至 2026-12-06。

**黎曼猜想（RH）案例。**

- 属实：2026-11-20，Anthropic 的数学家 Levent Alpöge 说他与 Claude 找到了 RH 以及狄利克雷 L 函数 GRH 的证明，原话语气是「I believe I have...」。来源：[Nature](https://www.nature.com/articles/d41586-026-03812-7)、[Scientific American](https://www.scientificamerican.com/article/anthropic-mathematician-claims-to-prove-riemann-hypothesis-most-famous-problem-in-all-of-math/)。
- Lean 形式化证明有 175,187 个文件、约 1700 万行。滑铁卢大学的 Rubinstein 验证：全部编译通过；五个主定理只依赖三条标准公理（propext、Classical.choice、Quot.sound），没有 sorryAx；重放 Lean 内核，全部 175,187 个模块通过；另一个独立内核 nanoda 检查了 1,484,729 条声明，没有错误。MIT 的 Andrew Sutherland 独立编译，结论相同。见 [Rubinstein 页面](https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/) 和 [验证记录](https://mrubinst.github.io/grh-lean-verification)。
- 11-25，Luke Sernau 等发布了缩短版 Lean 证明（紧凑版约 7.6 万行，可读版约 30 万行），定理陈述相同，Rubinstein 验证通过。
- 人写的文档只有：45 页的缩短版提纲，和 265 页的 zeta 讲解稿（作者标注未完成）。
- 同一天还有一篇纯人类写的竞争性预印本（Masullo，由 Ravi Vakil 公布）。
- 现状：机器检查通过，已有多方独立证实；但没有经过同行评审，数学界还没有完全接受，也没有完全理解。Maynard 的说法是「suspects the proof will hold up」；Granville 批评四页说明「garbled」，并质疑发布时机（紧随 Anthropic 上市）。

**Lean 怎么验证「人看不懂的证明」。**

- 定理是类型，证明是值（Curry-Howard）。内核只做机械的类型检查，不信任上层的 tactic 和自动化。示意：`theorem two_add_two : 2 + 2 = 4 := rfl`（示意，未在本机运行）。
- 人必须读懂的只有两处：定理陈述和公理列表。陈述直接用 Mathlib 自带的 `RiemannHypothesis`：

$$
\forall s \in \mathbb{C},\ \zeta(s)=0,\ s \ne -2(n+1)\ (n\in\mathbb{N}),\ s \ne 1 \ \Rightarrow\ \operatorname{Re}(s)=\tfrac12 .
$$

  这是对 Mathlib 定义的口语化改写；$s \ne 1$ 是因为 Mathlib 在极点处放了占位值。
- Mathlib 没有覆盖所有数学。不存在「外部引用」：用到的结果要么在 Mathlib 里，要么在项目内被写出并证明，否则编译失败。从 `riemannHypothesis` 递归收集依赖，得到 1,478,198 条声明，其中没有 sorryAx。项目庞大，主要原因之一是重新形式化了 Mathlib 缺少的已发表结果；很多语句是最终定理没用到的平行或早期表述。

## 我的提问

### Q1：人看不懂的证明，凭什么相信它？

Lean 内核只做机械检查，证明本身不用人读。人只需要读懂两样东西：定理陈述和公理列表。验证方又独立：Rubinstein 和 Sutherland 各自编译，nanoda 作为第二个内核重新检查。所以相信的是「证明与陈述匹配」，不是相信证明过程。

### Q2：Lean 验证通过，是不是就等于证明了想证的命题？

不等于。Lean 保证「证明匹配陈述」，不保证「陈述就是想证的数学命题」。陈述写错会照样通过，所以要人工对照 Mathlib 的标准版本。内核理论上也可能有 bug，所以才用第二个独立内核。可验证的是「验证」，不是「提出问题、选定义、判断意义」。

### Q3：Mathlib 没有的定理怎么办？

必须自己写并证明，否则编译不过。这就是项目庞大的主要原因。至于是否并入 Mathlib，受人工审阅和维护成本限制；也可以作为独立库被 import。我没有查到官方的并入计划，证据不足。

## 局限与疑问

- 这是随笔，没有实验，论点是论证不是证据；没有同行评审。
- 我没有核对的部分：Tu & Chen 的蛋白序列数字（54% 对 9%）；文中 Tao 的引文「digestion process will take some time」；文中「25 万页」的说法我没找到来源，证据不足。
- RH 的证明机器检查通过，但没有经过同行评审，数学界尚未完全接受。我没有自己运行 Lean 或重新编译，上面的验证数字来自 Rubinstein 的页面。
- 示例代码 `two_add_two` 只是示意，没有在本机运行。
- 论证有一个缺口：「验证」仍然要人读懂「要验证什么」，也就是陈述、指标、定义。完全不需要人理解，这个说法比 Lean 的实际情况强。

## 我的判断

论点方向可信，但「不需要理解」要打折：人理解的部分只是从整个证明缩到了陈述和公理列表，没有消失。对我的工作，启发在验证端：

- 做科研 agent，重点放在独立于生成者的检查：预测附带可推翻的条件，并保留原始记录。
- 视频生成里 FVD、VBench 等是压缩后的验证；对标时应问对方公布的是压缩数字，还是可复查的记录（逐样本输出和评测记录）。
- 评测指标定义、数据划分、泄漏检查，相当于 Lean 里「人必须读懂的陈述」；评测写错，就是陈述写错但验证通过。
- 待验证：我们的自动评测里，有哪些指标是生成者看不到的独立检查？没有的话，agent 自己报告的提升就没有被验证。

## 下次只看这些

1. 作者的主张：科学只需要结果能被独立验证，不需要人理解；三个条件是保留完整记录、预测可推翻、验证独立于预测者。这是随笔，没有实验。
2. 黎曼猜想案例：Lean 证明已被多方独立编译验证，但没有同行评审，数学界尚未接受；Lean 只保证「证明匹配陈述」，陈述写错照样通过。
3. 对评测的启发：人必须读懂的是陈述（指标定义、数据划分），问清楚自己有没有生成者看不到的独立检查。
