# 复现算法列表与顺序

顺序原则：**召回 → 排序 → 重排**（下游阶段复用上游产物：重排使用排序模型的打分作为初始序与输入特征），
每个阶段内 **从无参启发式 → 经典深度模型 → 序列 Transformer → 生成式 / 统一架构**，
共享组件逐步累积（SASRec block → HSTU block → OneTrans block → OneTrans-GSR decoder / reward model）。

| # | 阶段 | 算法 | 论文 | 核心要点 |
|---|---|---|---|---|
| 0 | 基础设施 | 数据下载 / 预处理 / 统一评估协议 | – | leave-one-out 全量排序；CTR AUC/GAUC；列表 NDCG |
| 1 | 召回 | **Pop / RecentPop**（热门召回） | – | 全局热度、时间衰减热度 |
| 2 | 召回 | **ItemCF**（i2i） | Sarwar et al., WWW'01 | 余弦相似 + 用户活跃度惩罚(IUF) + 近期行为加权 |
| 3 | 召回 | **Swing**（i2i） | Yang et al., Alibaba 2020 | 用户对共同交互的"秋千"结构，抑制热门噪声 |
| 4 | 召回 | **Two-Tower (DSSM / YouTubeDNN)** | Covington'16, Yi'19 | 双塔 + in-batch softmax + logQ 校正 + 混合负采样 |
| 5 | 召回 | **SASRec** | Kang & McAuley, ICDM'18 | 因果自注意力；原版 BCE 与全量 softmax 两个版本 |
| 6 | 召回 | **HSTU** | Zhai et al., ICML'24 | Pointwise aggregated attention (SiLU) + 相对位置/时间 bias + U 门控 |
| 7 | 召回 | **TIGER**（生成式召回） | Rajput et al., NeurIPS'23 | RQ-VAE 语义 ID + Transformer encoder-decoder + 前缀树约束 beam search |
| 8 | 排序 | **DIN / DCNv2+DIN**（基线） | Zhou'18, Wang'21 | target attention；DCNv2 特征交叉（OneTrans 论文的线上 base） |
| 9 | 排序 | **SASRec-Rank** | – | SASRec 编码历史 + target token |
| 10 | 排序 | **HSTU-Rank** | Zhai et al., ICML'24 | item / action 交错序列，在 target 位置预测 action |
| 11 | 排序 | **OneTrans** | Zhang et al., WWW'26 | 统一 tokenizer（S/NS tokens）、混合参数化、因果注意力、金字塔裁剪 |
| 12 | 重排 | **MMR / DPP** | Carbonell'98, Chen'18 | 相关性-多样性权衡的贪心选择 |
| 13 | 重排 | **DLCM / PRM** | Ai'18, Pei'19 | 列表上下文建模（GRU / Transformer）+ listwise loss |
| 14 | 重排 | **Seq2Slate** | Bello et al., 2018 | Pointer network 自回归生成列表 |
| 15 | 重排 | **OneTrans-GSR** | ByteDance, arXiv 2611.04720 | OneTrans 主干：slate 级奖励模型（EOS readout）+ prefill 自回归解码器（cos/τ 打分，stop-grad）+ GMR-PO 强化后训练 |

## 数据集 × 轨道

| | ML-1M | KuaiRand-Pure | Amazon Beauty |
|---|---|---|---|
| 召回 (1–7) | ✅ | ✅ | ✅ |
| 排序 (8–11) | ✅（rating≥4 为正） | ✅（真实曝光 + 点击） | ❌（无负反馈/曝光日志） |
| 重排 (12–15) | ✅ | ✅（多目标：click / long_view / like） | ❌ |

## 计算资源说明
复现环境为 **4 核 CPU、无 GPU**，因此所有模型使用缩小后的配置（层数 / 维度 / epoch 见各结果 JSON 中的 `config`），
重点是方法之间在同一协议下的相对比较，而非追平论文绝对数值。
