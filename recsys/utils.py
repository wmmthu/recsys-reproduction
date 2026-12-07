import json
import os
import random
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_torch(threads=None):
    torch.set_num_threads(int(os.environ.get("THREADS", 0)) or threads or os.cpu_count() or 4)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return time.time() - self.t0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_result(track, dataset, model, metrics, config=None, extra=None):
    d = os.path.join(RESULTS, track)
    os.makedirs(d, exist_ok=True)
    rec = {"track": track, "dataset": dataset, "model": model, "metrics": metrics,
           "config": config or {}, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        rec.update(extra)
    path = os.path.join(d, f"{dataset}__{model}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False, default=float)
    log(f"saved {path}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)))
    return rec


def pad_left(seqs, maxlen, dtype=np.int64):
    """Left-pad (keep most recent `maxlen`) a list of 1-d arrays -> [B, maxlen]."""
    out = np.zeros((len(seqs), maxlen), dtype=dtype)
    for i, s in enumerate(seqs):
        s = s[-maxlen:]
        if len(s):
            out[i, maxlen - len(s):] = s
    return out
