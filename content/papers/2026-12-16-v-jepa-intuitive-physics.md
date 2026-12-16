---
title: "Intuitive physics understanding emerges from self-supervised pretraining on natural videos"
paper_url: "https://arxiv.org/abs/2502.11831"
authors: "Quentin Garrido et al."
venue: "arXiv"
published: "2025"
read_date: "2026-12-16"
read_at: "2026-12-16T13:46:45+08:00"
status: "已读"
tags: ["World Models", "Evaluation"]
search_terms: ["V-JEPA", "IntPhys", "GRASP", "InfLevel", "violation of expectation", "10.48550/arXiv.2502.11831"]
one_liner: "在成对视频中，V-JEPA 用预测未来特征与真实未来特征的误差作为惊讶度，辨别哪条续写违背直觉物理。"
---

## 研究问题

在自然视频上做自监督的 V-JEPA，能否仅凭预测误差识别物体突然消失、改形或运动不连续？论文把婴儿研究中的预期违背范式转成一个成对视频排序实验。

## 核心方法

- **预训练。** 从自然视频遮掉时空块，上下文编码器读可见部分，预测器输出被遮位置的特征，EMA 目标编码器看完整视频并取相同位置的特征。训练损失是两份特征的 L1 距离。
- **评测。** 冻结预训练网络，把遮挡方式改成只给每个滑窗的前 $C$ 帧。预测器输出后 $M$ 帧的特征，目标编码器看包含真实后续的完整窗口并取末尾 $M$ 帧。预测与观测的 L1 误差就是附录 A.7 式 S2 的瞬时惊讶度。$V$ 是待判的视频，$f$、$p$、$g$ 分别是上下文编码器、预测器和目标编码器，$g_{\rm future}$ 只返回目标位置。

$$
S_t=\left\|p_\phi(f_\theta(V_{t:t+C}))-g_{\psi,\rm future}(V_{t:t+C+M})\right\|_1.
$$

- **成对判分。** 每条视频单独滑窗打分。附录 A.7 中实际起始帧步长为 2，IntPhys 对每个起点取不同上下文长度中的最小惊讶度，再汇总为整条视频的平均惊讶度。例子是球滚到挡板后，一条合理续写中球从另一侧出现，另一条续写中球凭空消失。若后者的整段误差更高，这一对判对。这个例子说明计分过程，图 1C 展示的是另一种形状违背示例。

![图 1 展示 V-JEPA 的遮挡预训练、未来表征误差和三个物理直觉基准的成对结果](media/v-jepa-intuitive-physics/surprise-evaluation.webp "论文图 1 A–C（裁剪）。来源为 Garrido 等，arXiv:2502.11831v1，CC BY 4.0。")

## 关键发现

图 1A 的 98%（95% CI 95%–99%）是 IntPhys **开发集视频对**的正确排序率。分母按可能／不可能的匹配对计，一对贡献一次判断。附录 A.4、A.7 和 D 给出的开发集规模是三个性质、每个性质 120 条视频。公开实现将同场景的四条视频配成两对，对应每个性质 60 对、合计约 180 对。同图 GRASP 和 InfLevel-lab 的成对结果分别是 66% 和 62%。单条视频缺少同场景对照，附录用最大惊讶度与 AUROC 单独评估。[论文图 1 与附录 A.4、A.7、D](https://arxiv.org/html/2502.11831) · [官方配对代码](https://github.com/facebookresearch/jepa-intuitive-physics/blob/302a2e821d908b4a8667e0c0e48fe733e43c9156/evaluation_code/evals/intuitive_physics/utils.py#L168-L174) · [官方评分代码](https://github.com/facebookresearch/jepa-intuitive-physics/blob/302a2e821d908b4a8667e0c0e48fe733e43c9156/evaluation_code/evals/intuitive_physics/eval.py#L261-L282)

## 我的提问

### Q1：模型在“生成未来”，还是在事后知道哪里奇怪？

给定过去帧时，模型只能输出未来的预测特征。要给某条真视频打分，还需要观察它实际发生的后续并编码后逐位置相减。这个实验把未来观测当作评分参照，预测器没有用它作输入。对照 [LeVJEPA Scaling](https://junsongc.top/paper-recap/#paper=levjepa-scaling)，后者预训练比较的是同一时间窗内的局部与全局特征。

## 局限与疑问

论文的 zero-shot 指冻结模型、未用基准视频预训练或做任务适配。报告仍涉及上下文和帧率的评测设置选择。场景匹配能压低外观差异的影响，单条真实视频和其他物理现象的可靠性需要各自评测。

## 我的判断

要检验视频表征是否学会某种动态规律，可以先做可控的成对干预，只改期望被违背的一处，按时间检查误差是否真在事发附近上升。

## 下次只看这些

1. 图 1B 是自然视频遮块预训练，图 1C 是过去预测未来特征并与已观测未来比较。
2. 98% 数的是 IntPhys 开发集成对排序，单视频另看附录的 AUROC。
