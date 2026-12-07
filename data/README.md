# 数据集 (Datasets)

| 数据集 | 来源 | License | 仓库内是否包含 | 用于 |
|---|---|---|---|---|
| **MovieLens-1M** | [GroupLens](https://grouplens.org/datasets/movielens/1m/)（镜像：Zenodo record 14467693，md5 与官方一致） | 禁止再分发 | ❌ 不包含，运行 `scripts/download_data.sh` 获取 | 召回 / 排序 / 重排 |
| **KuaiRand-Pure** | [kuairand.com](https://kuairand.com/)，Zenodo record 10439422 | CC BY-SA 4.0（见 `raw/kuairand-pure/LICENSE`） | ✅ `raw/kuairand-pure/KuaiRand-Pure.tar.gz` + `processed/kuairand/` | 召回 / 排序 / 重排 |
| **Amazon Beauty (2014, 5-core)** | [McAuley Lab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) (snap.stanford.edu) | 学术研究用途 | ✅ `raw/amazon-beauty/reviews_Beauty_5.json.gz`、`meta_Beauty_5core.json.gz`（只保留 5-core 中 12,101 个商品的元数据）+ `processed/beauty/` | 召回（含 TIGER 语义 ID） |

校验和见 `raw/MD5SUMS`。完整 Beauty 元数据（95 MB）可用 `FULL_META=1 scripts/download_data.sh` 下载。

## 预处理

```bash
bash scripts/download_data.sh          # 下载 ML-1M（以及缺失的其它文件），校验 md5
python scripts/preprocess.py           # 生成 data/processed/<dataset>/*.parquet
```

### 召回轨道 (retrieval_seqs / retrieval_items)
- 正反馈序列，按时间排序，user-item 去重（保留首次），迭代 5-core 过滤。
  - ML-1M：全部评分视为隐式反馈 → 6,040 users / 3,416 items / 999,611 interactions（与 SASRec / HSTU 论文一致）
  - Beauty：5-core reviews → 22,363 / 12,101 / 198,502（与 SASRec / TIGER 论文一致）
  - KuaiRand：standard log 中 `is_click=1` 的曝光 → 22,785 / 5,780 / 640,046
- 切分：leave-one-out（最后一个 test，倒数第二个 valid），全量物品排序评估（不采样负例），屏蔽历史物品。

### 排序 / 重排轨道 (rank_events / rank_users / rank_items)
- **KuaiRand**：standard 曝光日志（1,436,609 条，CTR=46.0%），label=`is_click`，另含 long_view / like / follow / comment / forward。
  按日期切分：train ≤ 04-26（1,237,721），valid 04-27~05-01（86,133），test 05-02~05-08（112,755）。
  history action：1=曝光未点击，2=点击，3=点击且有深度互动。
- **ML-1M**：全部评分，label = rating ≥ 4（57.5%），history action = rating(1..5)。
  每个用户按时间切分：最后 10% test、前一个 10% valid、其余 train。
- 重排列表：将每个用户在 valid / test 时段的曝光按时间顺序每 10 个切为一个列表（request），valid 列表用于训练重排模型，test 列表用于评估。
