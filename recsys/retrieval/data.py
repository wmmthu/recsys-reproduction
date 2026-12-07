"""Leave-one-out retrieval data + full-ranking evaluator shared by every retrieval model."""
import os

import numpy as np
import pandas as pd
import torch

from recsys.metrics import rank_of_target, retrieval_metrics
from recsys.utils import DATA, pad_left

TS_SCALE = {"kuairand": 1000}  # convert timestamps to seconds


class RetrievalData:
    def __init__(self, name):
        self.name = name
        d = os.path.join(DATA, name)
        seqs = pd.read_parquet(os.path.join(d, "retrieval_seqs.parquet"))
        self.items = pd.read_parquet(os.path.join(d, "retrieval_items.parquet")).sort_values("item").reset_index(drop=True)
        self.n_items = len(self.items)  # item ids are 1..n_items, 0 = padding
        seqs = seqs.sort_values(["user", "ts"], kind="stable")
        self.n_users = int(seqs.user.max())
        users = seqs.user.to_numpy()
        bounds = np.flatnonzero(np.diff(users)) + 1
        it = np.split(seqs.item.to_numpy(), bounds)
        ts = np.split((seqs.ts.to_numpy() // TS_SCALE.get(name, 1)).astype(np.int64), bounds)
        self.users = users[np.r_[0, bounds]]
        assert (self.users == np.arange(1, self.n_users + 1)).all()
        self.seq = [np.zeros(0, np.int64)] + it
        self.ts = [np.zeros(0, np.int64)] + ts
        self.raw_user = np.r_[[None], seqs.raw_user.to_numpy()[np.r_[0, bounds]]]

    # ---- splits: training uses seq[:-2]; valid predicts seq[-2] from seq[:-2]; test predicts seq[-1] from seq[:-1]
    def train_seq(self, u):
        return self.seq[u][:-2]

    def train_ts(self, u):
        return self.ts[u][:-2]

    def split_inputs(self, users, split):
        cut = -2 if split == "valid" else -1
        seqs = [self.seq[u][:cut] for u in users]
        tss = [self.ts[u][:cut] for u in users]
        tgt = np.array([self.seq[u][cut] for u in users])
        tgt_ts = np.array([self.ts[u][cut] for u in users])
        return seqs, tss, tgt, tgt_ts

    def item_popularity(self):
        pop = np.zeros(self.n_items + 1, np.float64)
        for u in self.users:
            np.add.at(pop, self.train_seq(u), 1)
        return pop

    def stats(self):
        lens = np.array([len(s) for s in self.seq[1:]])
        return {"users": int(self.n_users), "items": int(self.n_items), "interactions": int(lens.sum()),
                "avg_len": float(lens.mean()), "density": float(lens.sum() / self.n_users / self.n_items)}


@torch.no_grad()
def evaluate(score_fn, data, split="test", batch_size=512, ks=(5, 10, 20, 50, 200), users=None):
    """score_fn(users, seqs, tss, tgt_ts) -> torch.FloatTensor [B, n_items+1]. History items are masked."""
    users = data.users if users is None else users
    ranks = []
    for b in range(0, len(users), batch_size):
        ub = users[b:b + batch_size]
        seqs, tss, tgt, tgt_ts = data.split_inputs(ub, split)
        scores = score_fn(ub, seqs, tss, tgt_ts).float().clone()
        scores[:, 0] = -float("inf")
        rows = np.concatenate([np.full(len(s), i) for i, s in enumerate(seqs)])
        cols = np.concatenate(seqs)
        scores[torch.as_tensor(rows), torch.as_tensor(cols)] = -float("inf")
        ranks.append(rank_of_target(scores, torch.as_tensor(tgt)))
    return retrieval_metrics(np.concatenate(ranks), ks)


def batch_seqs(seqs, maxlen):
    return torch.as_tensor(pad_left(seqs, maxlen))
