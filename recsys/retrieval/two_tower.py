"""Two-tower retrieval (DSSM / YouTubeDNN style) with in-batch softmax + logQ sampling-bias correction
(Yi et al., RecSys'19), user/item side features and a pooled behaviour sequence on the user side."""
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.nn import MLP
from recsys.retrieval.data import evaluate
from recsys.utils import DATA, Timer, log, pad_left

ITEM_FEATS = {"ml-1m": ["genre1", "genre2", "genre3", "year_bucket"],
              "kuairand": ["author_id", "video_type", "upload_type", "visible_status", "music_type", "tag1",
                           "dur_bucket", "upload_age"],
              "beauty": ["brand", "cat2", "cat3", "price_bucket"]}


def user_feature_table(data):
    """[n_users+1, F] categorical user features joined from the ranking user table (none for Beauty)."""
    p = os.path.join(DATA, data.name, "rank_users.parquet")
    if not os.path.exists(p):
        return np.zeros((data.n_users + 1, 0), np.int64), []
    uf = pd.read_parquet(p)
    cols = [c for c in uf.columns if c not in ("user", "raw_user")]
    m = pd.DataFrame({"raw_user": data.raw_user[1:]}).merge(uf, on="raw_user", how="left").fillna(0)
    return np.vstack([np.zeros((1, len(cols)), np.int64), m[cols].to_numpy(np.int64)]), cols


class TwoTower(nn.Module):
    def __init__(self, n_items, item_feats, user_feats, d=64, hidden=256, dropout=0.1, temp=0.05):
        super().__init__()
        self.temp = temp
        self.register_buffer("item_feats", torch.as_tensor(item_feats))  # [n_items+1, Fi]
        self.register_buffer("user_feats", torch.as_tensor(user_feats))  # [n_users+1, Fu]
        self.item_id = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.item_side = nn.ModuleList([nn.Embedding(int(c) + 1, d // 2) for c in item_feats.max(0)]) \
            if item_feats.shape[1] else nn.ModuleList()
        self.user_side = nn.ModuleList([nn.Embedding(int(c) + 1, d // 2) for c in user_feats.max(0)]) \
            if user_feats.shape[1] else nn.ModuleList()
        self.hist_id = nn.Embedding(n_items + 1, d, padding_idx=0)
        di = d + len(self.item_side) * d // 2
        du = 2 * d + len(self.user_side) * d // 2
        self.item_mlp = MLP([di, hidden, d], dropout)
        self.user_mlp = MLP([du, hidden, hidden, d], dropout)
        for e in [self.item_id, self.hist_id]:
            nn.init.normal_(e.weight, std=0.05)

    def item_vec(self, items):
        f = self.item_feats[items]
        x = [self.item_id(items)] + [emb(f[..., k]) for k, emb in enumerate(self.item_side)]
        return F.normalize(self.item_mlp(torch.cat(x, -1)), dim=-1)

    def user_vec(self, users, hist):
        m = (hist > 0).float().unsqueeze(-1)
        h = self.hist_id(hist)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        last = h[:, -1]
        f = self.user_feats[users]
        x = [mean, last] + [emb(f[:, k]) for k, emb in enumerate(self.user_side)]
        return F.normalize(self.user_mlp(torch.cat(x, -1)), dim=-1)

    def all_items(self):
        return self.item_vec(torch.arange(self.item_feats.size(0)))


def build_samples(data, maxlen):
    us, hist, tgt = [], [], []
    for u in data.users:
        s = data.train_seq(u)
        for t in range(1, len(s)):
            us.append(u); hist.append(s[max(0, t - maxlen):t]); tgt.append(s[t])
    return np.array(us), pad_left(hist, maxlen), np.array(tgt)


def run(data, args):
    cfg = dict(d=64, hidden=256, dropout=0.1, temp=0.05, lr=1e-3, batch_size=1024, maxlen=50,
               max_epochs=40, patience=3, wd=1e-6)
    cfg.update(args)
    item_feats = data.items[ITEM_FEATS[data.name]].to_numpy(np.int64)
    item_feats = np.vstack([np.zeros((1, item_feats.shape[1]), np.int64), item_feats])
    user_feats, ucols = user_feature_table(data)
    model = TwoTower(data.n_items, item_feats, user_feats, cfg["d"], cfg["hidden"], cfg["dropout"], cfg["temp"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    U, H, T = build_samples(data, cfg["maxlen"])
    # logQ correction: in-batch negatives are sampled proportionally to item frequency in the training stream
    logq = torch.as_tensor(np.log(np.bincount(T, minlength=data.n_items + 1) / len(T) + 1e-12), dtype=torch.float32)
    log(f"two-tower: {len(T)} training samples, user feats={ucols}")
    rng = np.random.default_rng(0)
    val_users = rng.choice(data.users, min(4000, len(data.users)), replace=False)

    @torch.no_grad()
    def score_fn(users, seqs, tss, tgt_ts):
        iv = model.all_items()
        uv = model.user_vec(torch.as_tensor(users), torch.as_tensor(pad_left(seqs, cfg["maxlen"])))
        return uv @ iv.T

    best, best_state, bad, t = -1, None, 0, Timer()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(len(T))
        tot = 0.0
        for b in range(0, len(perm), cfg["batch_size"]):
            idx = perm[b:b + cfg["batch_size"]]
            u, h, y = torch.as_tensor(U[idx]), torch.as_tensor(H[idx]), torch.as_tensor(T[idx])
            uv, iv = model.user_vec(u, h), model.item_vec(y)
            logits = uv @ iv.T / cfg["temp"] - logq[y].view(1, -1)
            same = (y.view(-1, 1) == y.view(1, -1)) & ~torch.eye(len(y), dtype=torch.bool)
            logits = logits.masked_fill(same, -1e9)  # duplicates of the positive are not negatives
            loss = F.cross_entropy(logits, torch.arange(len(y)))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        v = evaluate(score_fn, data, "valid", users=val_users)
        log(f"[two-tower] ep{ep} loss={tot / len(T):.4f} valid NDCG@10={v['NDCG@10']:.4f} HR@50={v['HR@50']:.4f} ({t():.0f}s)")
        if v["NDCG@10"] > best:
            best, best_state, bad = v["NDCG@10"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state); model.eval()
    cfg.update(epochs_run=ep, user_feats=ucols, item_feats=ITEM_FEATS[data.name],
               params=sum(p.numel() for p in model.parameters()))
    return evaluate(score_fn, data, "valid"), evaluate(score_fn, data, "test"), cfg
