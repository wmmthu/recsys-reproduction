"""Train/evaluate a CTR ranking model. python scripts/run_ranking.py --dataset kuairand --model onetrans"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recsys.ranking.data import RankingData  # noqa: E402
from recsys.ranking.models import MODELS  # noqa: E402
from recsys.metrics import ctr_metrics  # noqa: E402
from recsys.utils import Timer, log, save_result, seed_all, setup_torch  # noqa: E402

DEFAULTS = {
    "ml-1m": dict(maxlen=50, batch_size=512, max_epochs=20, lr=1e-3),
    "kuairand": dict(maxlen=50, batch_size=1024, max_epochs=12, lr=1e-3),
}


@torch.no_grad()
def predict(model, data, ids, batch_size):
    model.eval()
    out = []
    for b in range(0, len(ids), batch_size):
        out.append(torch.sigmoid(model(data.batch(ids[b:b + batch_size]))).numpy())
    return np.concatenate(out)


def run(a):
    cfg = dict(d=32, dropout=0.1, patience=2, wd=1e-6, eval_sub=60000)
    cfg.update(DEFAULTS[a.dataset]); cfg.update(a.args)
    data = RankingData(a.dataset, cfg["maxlen"])
    log(a.dataset, "ranking", {"events": len(data.item), "items": data.n_items,
                               "pos_rate": round(float(data.label.mean()), 4),
                               "fields": len(data.ucols) + len(data.icols) + len(data.ccols)})
    Model = MODELS[a.model]
    kw = {}
    if a.model in ("sasrec", "hstu", "onetrans"):
        kw["maxlen"] = cfg["maxlen"]
    model = Model(data.feature_spec(), d=cfg["d"], dropout=cfg["dropout"], **kw)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    lossf = nn.BCEWithLogitsLoss()
    tr, va, te = data.idx[0], data.idx[1], data.idx[2]
    rng = np.random.default_rng(0)
    va_sub = rng.choice(va, min(cfg["eval_sub"], len(va)), replace=False)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{a.model}: {n_params/1e3:.1f}K params, train={len(tr)} valid={len(va)} test={len(te)}")
    best, best_state, bad, t = -1, None, 0, Timer()
    steps = 0
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for b in range(0, len(perm), cfg["batch_size"]):
            ids = perm[b:b + cfg["batch_size"]]
            bt = data.batch(ids)
            loss = lossf(model(bt), bt["label"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(ids); steps += 1
        p = predict(model, data, va_sub, cfg["batch_size"])
        m = ctr_metrics(data.user[va_sub], data.label[va_sub], p)
        log(f"[{a.model}] ep{ep} loss={tot/len(tr):.4f} valid AUC={m['AUC']:.4f} GAUC={m['GAUC']:.4f} ({t():.0f}s)")
        if m["AUC"] > best:
            best, best_state, bad = m["AUC"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    pv = predict(model, data, va, cfg["batch_size"])
    pt = predict(model, data, te, cfg["batch_size"])
    valid = ctr_metrics(data.user[va], data.label[va], pv)
    test = ctr_metrics(data.user[te], data.label[te], pt)
    cfg.update(epochs_run=ep, params=int(n_params), model=a.model)
    save_result("ranking", a.dataset, a.model + (f"_{a.tag}" if a.tag else ""), test, cfg,
                extra={"valid": valid, "train_time_s": round(t(), 1),
                       "data": {"events": int(len(data.item)), "items": int(data.n_items),
                                "pos_rate": float(data.label.mean())}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.args = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            a.args[k] = json.loads(v)
        except json.JSONDecodeError:
            a.args[k] = v
    seed_all(a.seed); setup_torch()
    run(a)
