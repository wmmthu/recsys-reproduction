"""Sequential retrieval: SASRec (original BCE), SASRec (sampled softmax), HSTU (sampled softmax)."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.nn import HSTUEncoder, SASRecEncoder
from recsys.retrieval.data import evaluate
from recsys.utils import Timer, log, pad_left

DEFAULTS = {
    "ml-1m": dict(maxlen=200, dropout=0.2, max_epochs=150),
    "beauty": dict(maxlen=50, dropout=0.5, max_epochs=150),
    "kuairand": dict(maxlen=50, dropout=0.3, max_epochs=100),
}


class SeqRetriever(nn.Module):
    def __init__(self, n_items, arch, d=64, n_layers=2, heads=1, dropout=0.2, maxlen=200, loss="ce", temp=0.05, n_neg=512):
        super().__init__()
        self.n_neg = n_neg
        self.arch, self.loss, self.temp, self.maxlen = arch, loss, temp, maxlen
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        self.register_buffer("sample_w", torch.ones(n_items + 1))  # negative-sampling weights (popularity)
        self.register_buffer("logq", torch.zeros(n_items + 1))     # log sampling prob, for logQ correction
        if arch == "hstu":
            self.enc = HSTUEncoder(d, n_layers, heads, dropout, maxlen)
        else:
            self.enc = SASRecEncoder(d, n_layers, heads, dropout, maxlen)

    def set_popularity(self, counts):
        """Negatives are drawn ∝ (count)^0.75 (popularity), with a matching logQ correction so the sampled
        softmax is an unbiased estimate of the full catalogue softmax (Yi et al. 2019)."""
        w = torch.as_tensor(counts, dtype=torch.float32).clamp(min=0) ** 0.75
        w[0] = 0.0
        self.sample_w.copy_(w)
        self.logq.copy_((w / w.sum()).clamp(min=1e-12).log())

    def encode(self, seq, ts, qts):
        valid = seq > 0
        x = self.item_emb(seq)
        if self.arch == "hstu":
            return self.enc(x, valid, ts, query_ts=qts)
        return self.enc(x, valid)

    def item_matrix(self):
        E = self.item_emb.weight
        return F.normalize(E, dim=-1) if self.loss == "ce" else E

    def logits(self, h):
        if self.loss == "ce":
            return F.normalize(h, dim=-1) @ self.item_matrix().T / self.temp
        return h @ self.item_matrix().T

    def train_loss(self, seq, ts, qts, tgt, n_items):
        h = self.encode(seq, ts, qts)
        m = tgt > 0
        if self.loss == "ce":  # sampled softmax: popularity-sampled shared negatives + logQ correction
            hq = F.normalize(h[m], dim=-1)
            t = tgt[m]
            neg = torch.multinomial(self.sample_w, self.n_neg, replacement=True)
            pos_l = (hq * F.normalize(self.item_emb(t), dim=-1)).sum(-1, keepdim=True) / self.temp - self.logq[t].unsqueeze(1)
            neg_l = hq @ F.normalize(self.item_emb(neg), dim=-1).T / self.temp - self.logq[neg].unsqueeze(0)
            neg_l = neg_l.masked_fill(neg.view(1, -1) == t.view(-1, 1), -1e9)  # remove accidental hits
            lg = torch.cat([pos_l, neg_l], 1)
            return F.cross_entropy(lg, torch.zeros(len(t), dtype=torch.long))
        # original SASRec: one uniformly sampled negative per position, binary cross-entropy
        neg = torch.randint(1, n_items + 1, tgt.shape)
        pos_l = (h * self.item_emb(tgt)).sum(-1)[m]
        neg_l = (h * self.item_emb(neg)).sum(-1)[m]
        return F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l)) + \
            F.binary_cross_entropy_with_logits(neg_l, torch.zeros_like(neg_l))


def make_batch(data, users, maxlen):
    seqs, tss, tgts, tgt_ts = [], [], [], []
    for u in users:
        s, t = data.train_seq(u)[-(maxlen + 1):], data.train_ts(u)[-(maxlen + 1):]
        seqs.append(s[:-1]); tgts.append(s[1:]); tss.append(t[:-1]); tgt_ts.append(t[1:])
    P = lambda x: torch.as_tensor(pad_left(x, maxlen))
    return P(seqs), P(tss), P(tgt_ts), P(tgts)


def scorer(model, maxlen):
    @torch.no_grad()
    def fn(users, seqs, tss, tgt_ts):
        seq = torch.as_tensor(pad_left(seqs, maxlen))
        ts = torch.as_tensor(pad_left(tss, maxlen))
        qts = torch.as_tensor(pad_left([np.r_[t[1:], tt] for t, tt in zip(tss, tgt_ts)], maxlen))
        h = model.encode(seq, ts, qts)[:, -1]
        return model.logits(h)
    return fn


def train_seq_model(data, arch, loss, args):
    cfg = dict(d=64, n_layers=2, heads=1 if arch == "sasrec" else 2, lr=1e-3, batch_size=128,
               eval_every=5, patience=4, temp=0.05, wd=0.0, n_neg=512)
    cfg.update(DEFAULTS[data.name]); cfg.update(args)
    model = SeqRetriever(data.n_items, arch, cfg["d"], cfg["n_layers"], cfg["heads"], cfg["dropout"],
                         cfg["maxlen"], loss, cfg["temp"], cfg["n_neg"])
    counts = np.ones(data.n_items + 1)
    for u in data.users:
        np.add.at(counts, data.train_seq(u), 1.0)
    model.set_popularity(counts)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=cfg["wd"])
    rng = np.random.default_rng(0)
    val_users = rng.choice(data.users, min(4000, len(data.users)), replace=False)
    best, best_state, bad, t = -1, None, 0, Timer()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(data.users)
        tot = 0.0
        for b in range(0, len(perm), cfg["batch_size"]):
            seq, ts, qts, tgt = make_batch(data, perm[b:b + cfg["batch_size"]], cfg["maxlen"])
            l = model.train_loss(seq, ts, qts, tgt, data.n_items)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item()
        if ep % cfg["eval_every"] == 0:
            model.eval()
            v = evaluate(scorer(model, cfg["maxlen"]), data, "valid", users=val_users)
            log(f"[{arch}/{loss}] ep{ep} loss={tot / (len(perm) / cfg['batch_size']):.4f} "
                f"valid NDCG@10={v['NDCG@10']:.4f} HR@10={v['HR@10']:.4f} ({t():.0f}s)")
            if v["NDCG@10"] > best:
                best, best_state, bad = v["NDCG@10"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    model.load_state_dict(best_state); model.eval()
    fn = scorer(model, cfg["maxlen"])
    cfg.update(arch=arch, loss=loss, epochs_run=ep, params=sum(p.numel() for p in model.parameters()))
    return evaluate(fn, data, "valid"), evaluate(fn, data, "test"), cfg


def run_sasrec_bce(data, args):
    return train_seq_model(data, "sasrec", "bce", args)


def run_sasrec(data, args):
    return train_seq_model(data, "sasrec", "ce", args)


def run_hstu(data, args):
    return train_seq_model(data, "hstu", "ce", args)
