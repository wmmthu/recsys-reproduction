# recsys-reproduction

主流推荐算法复现：**召回（热门 / i2i / 双塔 / 序列 / 生成式）→ 排序（DIN、SASRec、HSTU、OneTrans）→ 重排（MMR、DPP、DLCM、PRM、Seq2Slate、OneTrans-GSR）**，
在 MovieLens-1M、KuaiRand-Pure、Amazon Beauty 上用统一协议对比。

- 算法列表与复现顺序：[docs/ROADMAP.md](docs/ROADMAP.md)
- 数据集说明：[data/README.md](data/README.md)
- **完整对比结果：[RESULTS.md](RESULTS.md)**（37 次运行：召回 9×3 + 排序 5×2 + 重排 6×2）

## Quick start
```bash
pip install torch numpy pandas pyarrow scipy scikit-learn
bash scripts/download_data.sh      # ML-1M 需下载（license 不允许再分发），其余数据已在仓库中
python scripts/preprocess.py
```

## 结果速览 (Headline results)

> 环境：4 核 CPU 无 GPU，深度模型用缩小配置，重点是**同一协议下方法间的相对比较**而非论文绝对值。完整表格见 [RESULTS.md](RESULTS.md)。

**召回（test NDCG@10，全量物品排序；每数据集最优加粗）**

| 模型 | ML-1M | KuaiRand | Beauty |
| --- | --- | --- | --- |
| ItemCF | 0.0864 | 0.0427 | 0.0409 |
| Two-Tower | 0.1609 | 0.0471 | 0.0396 |
| SASRec (BCE 原版) | 0.1221 | 0.0453 | 0.0259 |
| SASRec (sampled-softmax) | 0.1508 | 0.0559 | 0.0514 |
| HSTU | **0.1820** | **0.0559** | **0.0550** |
| TIGER (生成式) | 0.1146 | 0.0402 | 0.0308 |

- **HSTU 在三个数据集上均最优**；sampled-softmax + logQ 修正使 SASRec 显著超过原版 BCE（+23%~+98% NDCG@10）。
- TIGER（RQ-VAE 语义 ID + 约束 beam search）在 CPU 缩小预算下大致与 ItemCF 同档、低于稠密序列模型——生成式检索在稀疏/短序列数据上的已知现象。

**排序（test AUC）**：ML-1M ~0.82、KuaiRand ~0.76；五个 CTR 模型（DIN / DCNv2+DIN / SASRec / HSTU / OneTrans）差距很小，SASRec-Rank 与 HSTU-Rank 略优。

**重排（test NDCG@5，base = 冻结 DIN 打分）**：学习式列表重排（DLCM 0.73 < PRM 0.73 < **Seq2Slate 0.85~0.91**）明显优于多样性启发式（MMR / DPP ≈ base）；Seq2Slate 在两数据集上均最优。
