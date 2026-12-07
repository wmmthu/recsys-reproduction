# recsys-reproduction

主流推荐算法复现：**召回（热门 / i2i / 双塔 / 序列 / 生成式）→ 排序（DIN、SASRec、HSTU、OneTrans）→ 重排（MMR、DPP、DLCM、PRM、Seq2Slate、OneTrans-GSR）**，
在 MovieLens-1M、KuaiRand-Pure、Amazon Beauty 上用统一协议对比。

- 算法列表与复现顺序：[docs/ROADMAP.md](docs/ROADMAP.md)
- 数据集说明：[data/README.md](data/README.md)
- 对比结果：[RESULTS.md](RESULTS.md)（复现完成后生成）

## Quick start
```bash
pip install torch numpy pandas pyarrow scipy scikit-learn
bash scripts/download_data.sh      # ML-1M 需下载（license 不允许再分发），其余数据已在仓库中
python scripts/preprocess.py
```
