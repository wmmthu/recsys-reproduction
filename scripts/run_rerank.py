"""Train/evaluate a re-ranking model. python scripts/run_rerank.py --dataset kuairand --model onetrans_gsr"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recsys.rerank.data import RerankData  # noqa: E402
from recsys.rerank import models as M  # noqa: E402
from recsys.rerank import generative as G  # noqa: E402
from recsys.utils import Timer, log, save_result, seed_all, setup_torch  # noqa: E402

RUN = {"mmr": M.run_mmr, "dpp": M.run_dpp, "dlcm": M.run_dlcm, "prm": M.run_prm,
       "seq2slate": G.run_seq2slate, "onetrans_gsr": G.run_onetrans_gsr}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(RUN))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--slate_len", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    args = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            args[k] = json.loads(v)
        except json.JSONDecodeError:
            args[k] = v
    seed_all(a.seed); setup_torch()
    data = RerankData(a.dataset, a.slate_len)
    t = Timer()
    valid, test, cfg = RUN[a.model](data, args)
    base_perm = M.eval_perms(lambda s: s["base_score"].argsort(1, descending=True).numpy(), data.slates[2],
                             data.extra_labels())
    cfg = dict(cfg, slate_len=a.slate_len, seed=a.seed, **args)
    save_result("rerank", a.dataset, a.model + (f"_{a.tag}" if a.tag else ""), test, cfg,
                extra={"valid": valid, "base_ranker_test": base_perm, "train_time_s": round(t(), 1),
                       "n_slates": {k: int(len(v["label"])) for k, v in data.slates.items() if v}})
