"""Re-ranking data: build slates (lists) from the ranking log, train a base DIN scorer once, and freeze
per-candidate feature vectors + base scores. All re-rankers operate on these frozen list tensors."""
import copy
import os

import numpy as np
import torch
import torch.nn as nn

from recsys.ranking.data import RankingData
from recsys.ranking.models import DIN
from recsys.metrics import ctr_metrics
from recsys.utils import Timer, log

TAG_COL = {"ml-1m": "genre1", "kuairand": "tag1"}


class RerankData:
    """A slate = a window of `slate_len` consecutive exposures of one user. We re-rank those candidates.
    Features: frozen DIN penultimate vector per candidate + base CTR score. Labels: click (+ extra labels)."""

    def __init__(self, name, slate_len=10, maxlen=50, base_epochs=4, batch_size=1024,
                 max_slates=(40000, 15000, 25000)):
        self.name, self.slate_len = name, slate_len
        self.max_slates = max_slates  # (train, valid, test) caps to bound memory on the CPU box
        self.rd = RankingData(name, maxlen)
        self.tag = self._tag_lookup()
        self.base = self._train_base(base_epochs, batch_size)
        self.slates = {s: self._build(s) for s in (0, 1, 2)}

    def _tag_lookup(self):
        import pandas as pd
        from recsys.utils import DATA
        items = pd.read_parquet(os.path.join(DATA, self.name, "rank_items.parquet"))
        col = TAG_COL[self.name]
        t = np.zeros(self.rd.n_items + 1, np.int64)
        t[items.item.to_numpy()] = items[col].to_numpy(np.int64)
        return t

    def _train_base(self, epochs, bs):
        rd = self.rd
        m = DIN(rd.feature_spec(), d=32, dropout=0.1)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-6)
        lossf = nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(0)
        tr = rd.idx[0]
        t = Timer()
        for ep in range(1, epochs + 1):
            m.train()
            perm = rng.permutation(tr)
            for b in range(0, len(perm), bs):
                ids = perm[b:b + bs]
                bt = rd.batch(ids)
                loss = lossf(m(bt), bt["label"])
                opt.zero_grad(); loss.backward(); opt.step()
            va = rng.choice(rd.idx[1], min(40000, len(rd.idx[1])), replace=False)
            with torch.no_grad():
                m.eval()
                p = torch.sigmoid(m(rd.batch(va))).numpy()
            au = ctr_metrics(rd.user[va], rd.label[va], p)["AUC"]
            log(f"[rerank base DIN] ep{ep} valid AUC={au:.4f} ({t():.0f}s)")
        m.eval()
        self.feature_dim = m.feature_dim
        return m

    @torch.no_grad()
    def _build(self, split):
        rd = self.rd
        ids = rd.idx[split]
        # group consecutive events of the same user into fixed-size slates
        order = ids[np.argsort(rd.user[ids] * 10**13 + rd.pos[ids], kind="stable")]
        slates = []
        i = 0
        u = rd.user[order]
        while i < len(order):
            j = i
            while j < len(order) and u[j] == u[i] and j - i < self.slate_len:
                j += 1
            win = order[i:j]
            i = j
            if len(win) == self.slate_len and rd.label[win].sum() >= 1:
                slates.append(win)
        if not slates:
            return None
        E = np.stack(slates)  # [n_slates, slate_len] event ids
        cap = self.max_slates[split]
        if len(E) > cap:  # subsample to bound frozen-feature memory (a few 10k slates is plenty)
            E = E[np.random.default_rng(0).choice(len(E), cap, replace=False)]
        feats, scores = [], []
        for b in range(0, len(E), 256):
            bt = rd.batch(E[b:b + 256].reshape(-1))
            f = self.base.features(bt)
            feats.append(f.numpy()); scores.append(torch.sigmoid(self.base.head(f)).numpy())
        F = np.concatenate(feats).reshape(len(E), self.slate_len, -1)
        S = np.concatenate(scores).reshape(len(E), self.slate_len)
        out = {
            "feat": torch.as_tensor(F, dtype=torch.float32),
            "base_score": torch.as_tensor(S, dtype=torch.float32),
            "item": torch.as_tensor(rd.item[E]),
            "label": torch.as_tensor(rd.label[E], dtype=torch.float32),
            "tag": torch.as_tensor(self.tag[rd.item[E]]),
            "event": E,
        }
        for c in rd.extra_labels:
            out[c] = torch.as_tensor(rd.extra[c][E], dtype=torch.float32)
        log(f"[rerank {self.name}] split{split}: {len(E)} slates of {self.slate_len}, "
            f"avg clicks/slate={out['label'].sum(1).mean():.2f}")
        return out

    def extra_labels(self):
        return self.rd.extra_labels
