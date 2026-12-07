# recsys 包结构

```
recsys/
  utils.py      通用工具（结果保存、padding、计时、随机种子）
  metrics.py    评估指标：召回(HR/NDCG/MRR)、排序(AUC/GAUC/LogLoss)、重排(NDCG/Click/MAP/Diversity)
  nn.py         共享网络模块：SASRec block、HSTU(含EMA时间偏置加速)、RMSNorm、MLP
  retrieval/    召回：data(leave-one-out全量评估) / heuristics(Pop,ItemCF,Swing) / two_tower / seq_models(SASRec,HSTU) / tiger(RQ-VAE语义ID+生成)
  ranking/      排序：data(CTR样本+历史) / models(DIN,DCNv2+DIN,SASRec-Rank,HSTU-Rank,OneTrans)
  rerank/       重排：data(slate构建+冻结base打分) / models(MMR,DPP,DLCM,PRM) / generative(Seq2Slate,OneTrans-GSR)
```
运行：`python scripts/run_{retrieval,ranking,rerank}.py --dataset <ds> --model <m>`，或 `bash scripts/run_all.sh <track>`。
