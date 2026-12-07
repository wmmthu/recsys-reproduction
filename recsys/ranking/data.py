"""CTR ranking data: per-event features + causal user-behaviour history, shared by all ranking models."""
import os

import numpy as np
import pandas as pd
import torch

from recsys.utils import DATA, pad_left

# categorical feature columns per dataset (cardinalities come from meta.json)
USER_FEATS = {
    "ml-1m": ["gender", "age", "occupation", "zip2"],
    "kuairand": ["user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
                 "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range"]
                + [f"onehot_feat{i}" for i in range(18)],
}
ITEM_FEATS = {
    "ml-1m": ["genre1", "genre2", "genre3", "year_bucket"],
    "kuairand": ["author_id", "video_type", "upload_type", "visible_status", "music_type", "tag1",
                 "dur_bucket", "upload_age"],
}
CTX_FEATS = {"ml-1m": ["hour", "weekday"], "kuairand": ["hour", "weekday", "tab"]}


class RankingData:
    def __init__(self, name, maxlen=50):
        self.name, self.maxlen = name, maxlen
        d = os.path.join(DATA, name)
        import json
        self.meta = json.load(open(os.path.join(d, "meta.json")))["ranking"]
        ev = pd.read_parquet(os.path.join(d, "rank_events.parquet"))
        users = pd.read_parquet(os.path.join(d, "rank_users.parquet")).drop(columns=["raw_user"], errors="ignore")
        items = pd.read_parquet(os.path.join(d, "rank_items.parquet"))
        self.ucols, self.icols, self.ccols = USER_FEATS[name], ITEM_FEATS[name], CTX_FEATS[name]
        self.n_items = int(ev.item.max())
        self.n_users = int(ev.user.max())
        self.extra_labels = self.meta.get("extra_labels", [])

        # feature cardinalities (max id + 1)
        self.card = {}
        for c in self.ucols:
            self.card[c] = int(users[c].max()) + 1
        for c in self.icols:
            self.card[c] = int(items[c].max()) + 1
        for c in self.ccols:
            self.card[c] = int(ev[c].max()) + 1
        self.n_actions = int(self.meta["n_actions"])

        # lookup tables aligned to id (row 0 = padding)
        self.user_feat = self._table(users, "user", self.ucols, self.n_users)
        self.item_feat = self._table(items, "item", self.icols, self.n_items)

        ev = ev.sort_values(["user", "ts"], kind="stable").reset_index(drop=True)
        self.ev = ev
        self.item = ev.item.to_numpy(np.int64)
        self.user = ev.user.to_numpy(np.int64)
        self.label = ev.label.to_numpy(np.float32)
        self.action = ev.action.to_numpy(np.int64)
        self.ctx = ev[self.ccols].to_numpy(np.int64)
        self.extra = {c: ev[c].to_numpy(np.float32) for c in self.extra_labels}
        self.split = ev.split.to_numpy(np.int8)
        # position of each event within its user's chronological list
        self.pos = ev.groupby("user").cumcount().to_numpy(np.int64)
        bounds = np.r_[0, np.flatnonzero(np.diff(self.user)) + 1, len(ev)]
        self.ustart = np.zeros(self.n_users + 2, np.int64)
        for i in range(len(bounds) - 1):
            self.ustart[self.user[bounds[i]]] = bounds[i]
        self.idx = {s: np.flatnonzero(self.split == s) for s in (0, 1, 2)}

    def _table(self, df, key, cols, n):
        t = np.zeros((n + 1, len(cols)), np.int64)
        d = df.sort_values(key)
        t[d[key].to_numpy()] = d[cols].to_numpy(np.int64)
        return t

    def history(self, event_ids):
        """Return (hist_items, hist_actions) [B, maxlen] left-padded, strictly before each event."""
        items, acts = [], []
        for e in event_ids:
            u, p = self.user[e], self.pos[e]
            st = self.ustart[u]
            lo = max(st, e - p, e - self.maxlen) if p > 0 else e
            s = slice(max(st, e - self.maxlen), e)
            items.append(self.item[s])
            acts.append(self.action[s])
        return pad_left(items, self.maxlen), pad_left(acts, self.maxlen)

    def batch(self, event_ids):
        e = np.asarray(event_ids)
        hi, ha = self.history(e)
        out = {
            "item": torch.as_tensor(self.item[e]),
            "user_feat": torch.as_tensor(self.user_feat[self.user[e]]),
            "item_feat": torch.as_tensor(self.item_feat[self.item[e]]),
            "ctx": torch.as_tensor(self.ctx[e]),
            "hist_item": torch.as_tensor(hi),
            "hist_action": torch.as_tensor(ha),
            "label": torch.as_tensor(self.label[e]),
            "user": torch.as_tensor(self.user[e]),
        }
        return out

    def feature_spec(self):
        return {"user": [(c, self.card[c]) for c in self.ucols],
                "item": [(c, self.card[c]) for c in self.icols],
                "ctx": [(c, self.card[c]) for c in self.ccols],
                "n_items": self.n_items, "n_actions": self.n_actions}
