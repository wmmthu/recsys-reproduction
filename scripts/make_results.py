"""Aggregate results/*/*.json into RESULTS.md with per-track, per-dataset comparison tables."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")

DATASETS = ["ml-1m", "kuairand", "beauty"]
DS_NAME = {"ml-1m": "MovieLens-1M", "kuairand": "KuaiRand-Pure", "beauty": "Amazon Beauty"}

RETRIEVAL_ORDER = ["pop", "recent_pop", "itemcf", "swing", "two_tower", "sasrec_bce", "sasrec", "hstu", "tiger"]
RETRIEVAL_NAME = {"pop": "Pop (热门)", "recent_pop": "RecentPop (时间衰减热门)", "itemcf": "ItemCF (i2i)",
                  "swing": "Swing (i2i)", "two_tower": "Two-Tower (双塔)", "sasrec_bce": "SASRec (BCE, 原版)",
                  "sasrec": "SASRec (sampled-softmax)", "hstu": "HSTU", "tiger": "TIGER (生成式)"}
RANK_ORDER = ["din", "dcn_din", "sasrec", "hstu", "onetrans"]
RANK_NAME = {"din": "DIN", "dcn_din": "DCNv2+DIN (base)", "sasrec": "SASRec-Rank", "hstu": "HSTU-Rank",
             "onetrans": "OneTrans"}
RERANK_ORDER = ["mmr", "dpp", "dlcm", "prm", "seq2slate", "onetrans_gsr"]
RERANK_NAME = {"mmr": "MMR", "dpp": "DPP", "dlcm": "DLCM", "prm": "PRM", "seq2slate": "Seq2Slate",
               "onetrans_gsr": "OneTrans-GSR"}


def load(track):
    out = {}
    for f in glob.glob(os.path.join(R, track, "*.json")):
        r = json.load(open(f))
        out.setdefault(r["dataset"], {})[r["model"]] = r
    return out


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "–"


def table(rows, header):
    line = "| " + " | ".join(header) + " |"
    sep = "| " + " | ".join("---" for _ in header) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    return f"{line}\n{sep}\n{body}\n"


def best_col(rows, col_idx, maximize=True):
    """Bold the best numeric value in a column (skip name column)."""
    vals = []
    for r in rows:
        try:
            vals.append(float(r[col_idx].replace("**", "")))
        except ValueError:
            vals.append(None)
    good = [v for v in vals if v is not None]
    if not good:
        return
    target = max(good) if maximize else min(good)
    for r, v in zip(rows, vals):
        if v == target:
            r[col_idx] = f"**{r[col_idx]}**"


def section_retrieval(md):
    data = load("retrieval")
    md.append("## 召回 (Retrieval)\n")
    md.append("协议：leave-one-out，对**全量物品**排序（不采样负例），屏蔽历史交互物品。指标为 test 集均值。\n")
    metrics = ["HR@10", "NDCG@10", "HR@50", "NDCG@50", "MRR"]
    for ds in DATASETS:
        if ds not in data:
            continue
        md.append(f"### {DS_NAME[ds]}\n")
        rows = []
        for m in RETRIEVAL_ORDER:
            if m not in data[ds]:
                continue
            mt = data[ds][m]["metrics"]
            rows.append([RETRIEVAL_NAME.get(m, m)] + [fmt(mt.get(k)) for k in metrics])
        for i in range(1, len(metrics) + 1):
            best_col(rows, i)
        note = ""
        tg = data[ds].get("tiger", {})
        if tg.get("config", {}).get("eval_users"):
            note = f"\n> TIGER 因 beam search 开销，在随机 {tg['config']['eval_users']} 个 test 用户上评估（beam={tg['config'].get('beam')}）；其余模型为全量 test 用户。\n"
        md.append(table(rows, ["模型"] + metrics) + note + "\n")


def section_ranking(md):
    data = load("ranking")
    md.append("## 排序 (Ranking, CTR)\n")
    md.append("协议：按时间切分 train/valid/test；指标为 test 集 AUC / GAUC(用户分组 AUC) / LogLoss。\n")
    for ds in ["kuairand", "ml-1m"]:
        if ds not in data:
            continue
        md.append(f"### {DS_NAME[ds]}" + (" (label = rating≥4)" if ds == "ml-1m" else " (label = is_click)") + "\n")
        rows = []
        for m in RANK_ORDER:
            if m not in data[ds]:
                continue
            mt = data[ds][m]["metrics"]
            p = data[ds][m]["config"].get("params", 0)
            rows.append([RANK_NAME.get(m, m), fmt(mt.get("AUC")), fmt(mt.get("GAUC")),
                         fmt(mt.get("LogLoss")), f"{p/1e3:.0f}K"])
        best_col(rows, 1); best_col(rows, 2); best_col(rows, 3, maximize=False)
        md.append(table(rows, ["模型", "AUC", "GAUC", "LogLoss", "#Params"]) + "\n")


def section_rerank(md):
    data = load("rerank")
    md.append("## 重排 (Re-ranking)\n")
    md.append("协议：将 test 时段曝光按时间切成固定长度 slate，重排候选以最大化列表效用。"
              "指标为 test 集均值；base ranker 为冻结 DIN 打分（降序）。\n")
    for ds in ["kuairand", "ml-1m"]:
        if ds not in data:
            continue
        md.append(f"### {DS_NAME[ds]}\n")
        metrics = ["NDCG@5", "NDCG@10", "Click@5", "MAP", "Diversity@5"]
        rows = [["Base ranker (DIN)"] + [fmt(next(iter(data[ds].values()))["base_ranker_test"].get(k)) for k in metrics]]
        for m in RERANK_ORDER:
            if m not in data[ds]:
                continue
            mt = data[ds][m]["metrics"]
            rows.append([RERANK_NAME.get(m, m)] + [fmt(mt.get(k)) for k in metrics])
        for i in range(1, len(metrics) + 1):
            best_col(rows, i)
        ex = [k for k in next(iter(data[ds].values()))["metrics"] if k.endswith("@5") and k.split("@")[0] not in
              ("NDCG", "Click", "Diversity")]
        md.append(table(rows, ["模型"] + metrics))
        if ex:
            md.append("\n多目标副标签（test 集，slate 前 5 位累计）：\n")
            rows2 = []
            for m in ["base"] + RERANK_ORDER:
                src = next(iter(data[ds].values()))["base_ranker_test"] if m == "base" else data[ds].get(m, {}).get("metrics")
                if not src:
                    continue
                rows2.append([("Base" if m == "base" else RERANK_NAME.get(m, m))] + [fmt(src.get(k)) for k in ex])
            md.append(table(rows2, ["模型"] + ex))
        md.append("")


def main():
    md = ["# 复现结果对比 (Reproduction Results)\n",
          "> 环境：4 核 CPU，无 GPU。所有深度模型使用缩小配置（见各 `results/*/*.json` 的 `config`），"
          "重点为**同一协议下方法间的相对比较**，而非论文绝对数值。每格最优值加粗。\n",
          "> 复现代码与运行命令见 [docs/ROADMAP.md](docs/ROADMAP.md) 与 `scripts/run_*.py`。\n"]
    section_retrieval(md)
    section_ranking(md)
    section_rerank(md)
    md.append("\n---\n生成：`python scripts/make_results.py`\n")
    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
