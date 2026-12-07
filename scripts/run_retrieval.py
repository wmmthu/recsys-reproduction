"""Run one retrieval model on one dataset and save results/retrieval/<dataset>__<model>.json

python scripts/run_retrieval.py --dataset ml-1m --model sasrec [--set key=value ...]
"""
import argparse
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recsys.retrieval.data import RetrievalData  # noqa: E402
from recsys.utils import Timer, log, save_result, seed_all, setup_torch  # noqa: E402

MODELS = {
    "pop": ("recsys.retrieval.heuristics", "run_pop"),
    "recent_pop": ("recsys.retrieval.heuristics", "run_recent_pop"),
    "itemcf": ("recsys.retrieval.heuristics", "run_itemcf"),
    "swing": ("recsys.retrieval.heuristics", "run_swing"),
    "two_tower": ("recsys.retrieval.two_tower", "run"),
    "sasrec_bce": ("recsys.retrieval.seq_models", "run_sasrec_bce"),
    "sasrec": ("recsys.retrieval.seq_models", "run_sasrec"),
    "hstu": ("recsys.retrieval.seq_models", "run_hstu"),
    "tiger": ("recsys.retrieval.tiger", "run"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--set", nargs="*", default=[], help="override hyper-parameters key=value (json values)")
    ap.add_argument("--tag", default="")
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
    data = RetrievalData(a.dataset)
    log(a.dataset, data.stats())
    mod, fn = MODELS[a.model]
    t = Timer()
    valid, test, cfg = getattr(importlib.import_module(mod), fn)(data, args)
    cfg = dict(cfg, **args, seed=a.seed)
    save_result("retrieval", a.dataset, a.model + (f"_{a.tag}" if a.tag else ""), test, cfg,
                extra={"valid": valid, "train_time_s": round(t(), 1), "data": data.stats()})
