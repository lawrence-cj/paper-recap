---
title: "Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning"
paper_url: "https://arxiv.org/abs/2612.06223v2"
authors: "Andy Zeyi Liu et al."
venue: "arXiv"
published: "2026"
read_date: "2026-12-16"
read_at: "2026-12-16T13:46:45+08:00"
status: "已精读"
tags: ["World Models", "Training & Optimization", "Data Curation"]
search_terms: ["LeVJEPA", "JEPA", "SIGReg", "scaling law", "SSv2", "LIBERO", "10.48550/arXiv.2612.06223"]
one_liner: "用同一段视频的局部和全局表征做自监督，分别拟合重复训练与近似单遍训练的规模规律，两种口径下最优模型规模都比片段数增长得快。"
---

## 研究问题

视频 JEPA 的编码器该做多大，有限算力该留给更多片段、更多遍历，还是更大的模型？这篇论文用约 17 万小时的视频混合数据和六档 5.49M–1.011B 参数的编码器拟合测试损失，再检查这个损失是否能预示识别和控制的下游成绩。架构沿用 [LeVJEPA 原论文](https://arxiv.org/abs/2608.27395) 的思路，主要贡献是规模实验与拟合。

## 核心方法

- **输入与输出。** 取同一个 16 帧窗口（8 fps，约 2 秒），构造一个 $224\times224$ 全局视图和六个 $96\times96$ 空间局部视图。每个视图随机丢掉 95% 的 patch token，再分别送进同一个视频 ViT。共享投影头把各路汇总全部 16 帧的 CLS 表征映射到 256 维。
- **损失比较什么。** 对同一片段，逐个比较局部表征 $z_v$ 与全局表征 $z_0$ 的均方距离。批内 SIGReg 再比较随机一维投影的经验分布和标准高斯分布，权重为 0.06。全批输出同一个向量会让第一项归零，但分布会集中在一个点，SIGReg 仍有损失。

$$
\ell=\frac{1}{6}\sum_{v=1}^{6}\mathbb{E}\!\left[\frac{\lVert z_0-z_v\rVert_2^2}{256}\right]+0.06\,\ell_{\mathrm{SIGReg}}.
$$

![LeVJEPA 的一个全局视图与六个局部视图经过共享编码器进入预测损失和 SIGReg](media/levjepa-scaling/method-overview.webp "论文图 2（裁剪）。来源为 Liu 等，arXiv:2612.06223v2，CC BY 4.0。")

- **重复训练。** 式 9 拟合训至收敛的实验，用 $N_{\rm eff}$ 衡量有限数据下有效的模型容量，用 $D_{\rm eff}$ 衡量数据量，重复访问同一来源的片段有递减权重。拟合采用稳定学习率阶段的检查点，每条训练运行等权。测试损失是 EMA 模型在留出片段上的同一预训练目标。

$$
\widehat\ell_{\rm conv}=0.110+7.969N_{\rm eff}^{-0.264}+25.483D_{\rm eff}^{-0.326}.
$$

- **一遍的口径。** 式 13 单独拟合名义一遍，即从 warmup 结束到最大来源 BVD 首次遍历完毕。小数据源在这期间已重采样，约 27% 的片段抽取来自重复访问。当式 13 取全新数据极限 $D_{\rm eff}=T$、$N_{\rm eff}=N$ 时，式 16 和表 5 给出下列分配。$C$ 是训练 FLOPs，$N_\star$ 是最优编码器参数量，$T_\star$ 是相应的片段抽取数，$E$ 是拟合的损失下限。

$$
\ell_\star-E\propto C^{-0.176},\qquad
N_\star\propto C^{0.699},\qquad
T_\star\propto C^{0.342},\qquad
T_\star\propto N_\star^{0.489}.
$$

## 关键发现

- 按全新数据极限外推，算力加 10 倍对应约 5.0 倍参数与 2.2 倍片段。重复训练的主拟合没有一个全区间通用的 $T_\star$ 对 $N_\star$ 指数。图 6 给出的局部对数斜率在 BVD 首遍附近由 0.845 降至 0.615。表 5 中 LeVJEPA 与 Chinchilla 的数据单位分别是视频片段和文本 token，比较的是分配曲线的形状。
- **SSv2。** 图 7 的 Pearson $r=-0.985$。统计点来自五个全量数据编码器各自在不同训练进度降学习率后得到的检查点，SSv2 用冻结编码器上的监督注意力探针测量。共享一次训练轨迹的检查点彼此相关。
- **LIBERO。** 图 7 的 Pearson $r=-0.871$，只用五个编码器的最终检查点。成功率来自另行用示范训练的策略。它支持用测试损失筛选这组配置，单靠这组相关系数无法估计换数据或换目标后的策略收益。[论文 §3–5、式 9/13/16、图 7 与表 5](https://arxiv.org/html/2612.06223v2)

## 我的提问

### Q1：用了因果注意力，预训练是在用前半段猜后半段吗？

例如同一段“两秒钟把杯子拿起来”的视频，局部视图可能只看见手和杯沿，全局视图还看见桌面。两路都覆盖从伸手到举杯的同一时间窗，损失比较两路的 CLS 向量。因果 mask 限制每个 patch token 只能看同帧和过去帧，便于增量编码，最终 CLS 仍汇总整窗。真正把未来 token 遮住并计预测误差的例子见 [V-JEPA 直觉物理](https://junsongc.top/paper-recap/#paper=v-jepa-intuitive-physics)。

### Q2：训练或部署需要语言模型吗？

视频预训练只有像素输入，输出是视觉表征，LLM 无需参与。LIBERO 另训的扩散 Transformer 控制策略接收冻结编码器的视觉特征、任务指令和机械臂状态，输出动作。语言条件属于这个下游策略，预训练损失仍只有跨视图匹配和 SIGReg。[论文 §2.1、§4、附录 G.2](https://arxiv.org/html/2612.06223v2)

## 局限与疑问

全新数据的分配是从有重复访问的名义一遍外推，证据来自固定数据混合、稀疏 patch 和该模型范围。不同数据源、目标函数和训练安排下的指数需要重新拟合。SIGReg 在这里约束投影端点，若要检查投影前是否也保留样本差异，可对照 [SADL](https://junsongc.top/paper-recap/#paper=sadl) 的诊断方法。

## 我的判断

预训练损失适合在同一数据与架构配方内筛选预算，尤其在全量跑探针前。比较新方案时，最好同时保留图 7 的损失—下游成对测量，并记录各来源的独立片段与累计访问量。

## 下次只看这些

1. 图 2 的七路都看同一个 16 帧窗口，损失是局部对全局表征加批内 SIGReg。
2. 主拟合给重复数据打折。式 16 的 $T_\star\propto N_\star^{0.489}$ 属于全新数据极限。
3. 图 7 的 SSv2 是多进度检查点，LIBERO 只有五个最终点。
