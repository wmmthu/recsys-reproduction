"""Re-ranking models operating on frozen slate features:
  heuristic : MMR, DPP          (greedy, trade relevance vs. diversity; tuned on valid)
  listwise  : DLCM, PRM         (GRU / Transformer list encoder, attention-rank loss)
  generative: Seq2Slate         (pointer network, REINFORCE with self-critic baseline)
              OneTrans-GSR       (slate reward model + autoregressive OneTrans decoder, GMR-PO)
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.nn import RMSNorm
from recsys.metrics import rerank_metrics
from recsys.utils import Timer, log


# ----------------------------------------------------------------------------- evaluation
def eval_perms(perm_fn, slates, extra_labels):
    perms = perm_fn(slates)
    extra = {c: slates[c].numpy() for c in extra_labels}
    return rerank_metrics(perms, slates["label"].numpy(), tags=slates["tag"].numpy(),
                          extra_labels=extra or None)


def listwise_loss(scores, labels):
    """Attention-rank / softmax cross-entropy: target = clicks normalised over the slate."""
    tgt = labels / labels.sum(1, keepdim=True).clamp(min=1)
    return -(tgt * F.log_softmax(scores, 1)).sum(1).mean()


def batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for b in range(0, n, bs):
        yield idx[b:b + bs]


# ----------------------------------------------------------------------------- heuristics
def _cosine(feat):
    f = F.normalize(feat, dim=-1)
    return (f @ f.transpose(1, 2)).clamp(-1, 1)  # [n, L, L]


def mmr_perm(slates, lam):
    s = slates["base_score"]
    S = _cosine(slates["feat"])
    n, L = s.shape
    perms = np.zeros((n, L), np.int64)
    chosen = torch.zeros(n, L, dtype=torch.bool)
    maxsim = torch.zeros(n, L)
    for t in range(L):
        mmr = (1 - lam) * s - lam * maxsim
        mmr = mmr.masked_fill(chosen, -1e9)
        pick = mmr.argmax(1)
        perms[:, t] = pick.numpy()
        chosen[torch.arange(n), pick] = True
        maxsim = torch.maximum(maxsim, S[torch.arange(n), pick])
    return perms


def run_mmr(data, args):
    tr, te = data.slates[1], data.slates[2]
    best = max([(rerank_metrics(mmr_perm(tr, l), tr["label"].numpy())["NDCG@5"], l)
                for l in np.linspace(0, 0.9, 10)])
    lam = best[1]
    log(f"MMR best lambda={lam:.2f} (valid NDCG@5={best[0]:.4f})")
    v = eval_perms(lambda s: mmr_perm(s, lam), tr, data.extra_labels())
    t = eval_perms(lambda s: mmr_perm(s, lam), te, data.extra_labels())
    return v, t, {"lambda": float(lam)}


def dpp_perm(slates, lam):
    """Fast greedy MAP inference for a DPP (Chen et al. 2018). L = diag(q) K diag(q),
    q = base score (quality), K = (1-lam) I + lam cosine (similarity)."""
    s = slates["base_score"].clamp(min=1e-4)
    n, L = s.shape
    K = (1 - lam) * torch.eye(L).unsqueeze(0) + lam * _cosine(slates["feat"]).clamp(min=0)
    Lk = s.unsqueeze(2) * K * s.unsqueeze(1)
    eps = 1e-6
    perms = np.zeros((n, L), np.int64)
    c = torch.zeros(n, L, L)
    d2 = torch.diagonal(Lk, dim1=1, dim2=2).clone()
    sel = []
    avail = torch.ones(n, L, dtype=torch.bool)
    for t in range(L):
        d2m = d2.masked_fill(~avail, -1e18)
        j = d2m.argmax(1)
        perms[:, t] = j.numpy()
        avail[torch.arange(n), j] = False
        if t < L - 1:
            Lj = Lk[torch.arange(n), j]                       # [n, L]
            cj = c[torch.arange(n), :, :][torch.arange(n), j] # [n, L] rows already filled
            ej = (Lj - torch.einsum("nk,nlk->nl", c[torch.arange(n), j], c)) / torch.sqrt(d2[torch.arange(n), j].clamp(min=eps)).unsqueeze(1)
            c[torch.arange(n), :, t] = ej
            d2 = d2 - ej ** 2
            d2[torch.arange(n), j] = -1e18
    return perms


def run_dpp(data, args):
    tr, te = data.slates[1], data.slates[2]
    best = max([(rerank_metrics(dpp_perm(tr, l), tr["label"].numpy())["NDCG@5"], l)
                for l in np.linspace(0, 0.9, 10)])
    lam = best[1]
    log(f"DPP best lambda={lam:.2f} (valid NDCG@5={best[0]:.4f})")
    v = eval_perms(lambda s: dpp_perm(s, lam), tr, data.extra_labels())
    t = eval_perms(lambda s: dpp_perm(s, lam), te, data.extra_labels())
    return v, t, {"lambda": float(lam)}


# ----------------------------------------------------------------------------- listwise scorers
class DLCM(nn.Module):
    """Deep Listwise Context Model (Ai et al. 2018): GRU over the base-sorted list, local score from
    the GRU state and each input vector."""

    def __init__(self, in_dim, d=64):
        super().__init__()
        self.proj = nn.Linear(in_dim + 1, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, feat, base):
        x = torch.cat([feat, base.unsqueeze(-1)], -1)
        order = base.argsort(1, descending=True)
        inv = order.argsort(1)
        xo = self.proj(torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, x.size(-1))))
        out, h = self.gru(xo)                                  # feed in base order
        s = self.score(torch.cat([out, h[-1:].transpose(0, 1).expand_as(out)], -1)).squeeze(-1)
        return torch.gather(s, 1, inv)                         # back to original order


class PRM(nn.Module):
    """Personalized Re-ranking Model (Pei et al. 2019): Transformer encoder over the slate set with a
    learned positional encoding of the initial order."""

    def __init__(self, in_dim, d=64, heads=2, layers=2, slate_len=10, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim + 1, d)
        self.pos = nn.Embedding(slate_len, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.score = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, feat, base):
        x = torch.cat([feat, base.unsqueeze(-1)], -1)
        order = base.argsort(1, descending=True)
        inv = order.argsort(1)
        pos = torch.arange(x.size(1)).unsqueeze(0)
        h = self.inp(torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))) + self.pos(pos)
        s = self.score(self.enc(h)).squeeze(-1)
        return torch.gather(s, 1, inv)


def train_listwise(model, data, args, name):
    cfg = dict(lr=1e-3, batch_size=256, max_epochs=40, patience=4, wd=1e-5)
    cfg.update(args)
    tr, va, te = data.slates[0], data.slates[1], data.slates[2]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rng = np.random.default_rng(0)

    def perm_fn(sl):
        model.eval()
        with torch.no_grad():
            return model(sl["feat"], sl["base_score"]).argsort(1, descending=True).numpy()

    best, best_state, bad, t = -1, None, 0, Timer()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        tot = 0.0
        for idx in batches(len(tr["label"]), cfg["batch_size"], rng):
            z = model(tr["feat"][idx], tr["base_score"][idx])
            loss = listwise_loss(z, tr["label"][idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        m = rerank_metrics(perm_fn(va), va["label"].numpy())
        if m["NDCG@5"] > best:
            best, best_state, bad = m["NDCG@5"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
        if ep % 5 == 0 or ep == 1:
            log(f"[{name}] ep{ep} loss={tot/len(tr['label']):.4f} valid NDCG@5={m['NDCG@5']:.4f} ({t():.0f}s)")
    model.load_state_dict(best_state)
    cfg.update(epochs_run=ep, params=sum(p.numel() for p in model.parameters()))
    return (eval_perms(perm_fn, va, data.extra_labels()), eval_perms(perm_fn, te, data.extra_labels()), cfg)


def run_dlcm(data, args):
    return train_listwise(DLCM(data.feature_dim), data, args, "DLCM")


def run_prm(data, args):
    return train_listwise(PRM(data.feature_dim, slate_len=data.slate_len), data, args, "PRM")
