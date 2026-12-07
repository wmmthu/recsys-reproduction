"""Shared neural building blocks: SASRec Transformer, HSTU, MLP, RMSNorm."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Sequential):
    def __init__(self, dims, dropout=0.0, act=nn.ReLU, last_act=False):
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or last_act:
                layers += [act(), nn.Dropout(dropout)]
        super().__init__(*layers)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def causal_mask(L, device=None):
    return torch.ones(L, L, dtype=torch.bool, device=device).tril()


# ----------------------------------------------------------------------------- SASRec
class MHA(nn.Module):
    """Multi-head attention on top of F.scaled_dot_product_attention with a boolean `allow` mask."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dropout = heads, dropout
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, xq, xkv, allow):
        B, Lq, d = xq.shape
        Lk = xkv.size(1)
        sh = lambda t, L: t.view(B, L, self.h, d // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(self.q(xq), Lq), sh(self.k(xkv), Lk), sh(self.v(xkv), Lk),
                                           attn_mask=allow.unsqueeze(1), dropout_p=self.dropout if self.training else 0.0)
        return self.o(a.transpose(1, 2).reshape(B, Lq, d))


class SASRecBlock(nn.Module):
    """Block of Kang & McAuley (2018) as in the reference implementation:
    Q = LN(x); x = Q + MHA(Q, x, x); x = LN(x); x = x + FFN(x)."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d, eps=1e-8)
        self.attn = MHA(d, heads, dropout)
        self.ln2 = nn.LayerNorm(d, eps=1e-8)
        self.ffn = nn.Sequential(nn.Linear(d, d), nn.Dropout(dropout), nn.ReLU(), nn.Linear(d, d), nn.Dropout(dropout))

    def forward(self, x, allow):
        # allow: [B, L, L] bool (True = may attend)
        q = self.ln1(x)
        x = q + self.attn(q, x, allow)
        x = self.ln2(x)
        return x + self.ffn(x)


class SASRecEncoder(nn.Module):
    def __init__(self, d, n_layers, heads, dropout, maxlen):
        super().__init__()
        self.pos = nn.Embedding(maxlen, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(d, heads, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d, eps=1e-8)
        self.d = d

    def forward(self, x, valid, allow=None):
        """x: [B, L, d] token embeddings (unscaled); valid: [B, L] bool."""
        B, L, _ = x.shape
        x = x * math.sqrt(self.d) + self.pos.weight[:L].unsqueeze(0)
        x = self.drop(x) * valid.unsqueeze(-1)
        if allow is None:
            allow = causal_mask(L, x.device).unsqueeze(0) & valid.unsqueeze(1)
        allow = allow | torch.eye(L, dtype=torch.bool, device=x.device).unsqueeze(0)  # never an empty row
        for blk in self.blocks:
            x = blk(x, allow) * valid.unsqueeze(-1)
        return self.ln(x)


# ----------------------------------------------------------------------------- HSTU
def rab_indices(query_ts, key_ts, maxlen, n_buckets=128):
    """Bucket indices for HSTU's relative attention bias (computed once, shared by all layers)."""
    L = key_ts.size(1)
    idx = torch.arange(L, device=key_ts.device)
    rel = ((idx.view(1, -1) - idx.view(-1, 1)) + maxlen - 1).clamp(0, 2 * maxlen - 2)  # j - i
    dt = (query_ts.unsqueeze(2) - key_ts.unsqueeze(1)).abs().float().clamp(min=1)
    tb = (torch.log(dt) / 0.301).long().clamp(0, n_buckets)
    return rel, tb


class _BucketGather(torch.autograd.Function):
    """w[idx] with a fast bincount-based backward (index_put_ accumulate is very slow on CPU)."""

    @staticmethod
    def forward(ctx, w, idx):
        ctx.save_for_backward(idx)
        ctx.n = w.numel()
        return w[idx]

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        gw = torch.bincount(idx.reshape(-1), weights=g.reshape(-1).double(), minlength=ctx.n).to(g.dtype)
        return gw, None


class RelativeBucketedTimeAndPositionBias(nn.Module):
    """rab^{p,t} of HSTU: learned bias over relative position and log-bucketed time difference."""

    def __init__(self, maxlen, n_buckets=128):
        super().__init__()
        self.pos_w = nn.Parameter(torch.empty(2 * maxlen - 1).normal_(0, 0.02))
        self.ts_w = nn.Parameter(torch.empty(n_buckets + 1).normal_(0, 0.02))

    def forward(self, rel, tb):
        return _BucketGather.apply(self.pos_w, rel).unsqueeze(0) + _BucketGather.apply(self.ts_w, tb)  # [B, L, L]


class HSTULayer(nn.Module):
    """Hierarchical Sequential Transduction Unit (Zhai et al., ICML'24):
    U,V,Q,K = split(SiLU(f1(LN(X))));  A = SiLU(QK^T + rab) / n ⊙ mask;  Y = X + f2(LN(A V) ⊙ U)."""

    def __init__(self, d, heads, dqk, dv, dropout, maxlen):
        super().__init__()
        self.h, self.dqk, self.dv = heads, dqk, dv
        self.ln_in = nn.LayerNorm(d)
        self.uvqk = nn.Linear(d, heads * (2 * dv + 2 * dqk))
        self.ln_attn = nn.LayerNorm(heads * dv)
        self.o = nn.Linear(heads * dv, d)
        self.drop = nn.Dropout(dropout)
        self.rab = RelativeBucketedTimeAndPositionBias(maxlen)

    def forward(self, x, allow_scaled, rel, tb):
        """allow_scaled: [B, L, L] float mask already divided by n (the sequence length)."""
        B, L, _ = x.shape
        u, v, q, k = torch.split(F.silu(self.uvqk(self.ln_in(x))),
                                 [self.h * self.dv, self.h * self.dv, self.h * self.dqk, self.h * self.dqk], -1)
        q = q.view(B, L, self.h, self.dqk).transpose(1, 2)
        k = k.view(B, L, self.h, self.dqk).transpose(1, 2)
        v = v.view(B, L, self.h, self.dv).transpose(1, 2)
        s = q @ k.transpose(-1, -2) + self.rab(rel, tb).unsqueeze(1)
        a = F.silu(s) * allow_scaled.unsqueeze(1)
        o = (a @ v).transpose(1, 2).reshape(B, L, self.h * self.dv)
        return x + self.o(self.drop(self.ln_attn(o) * u))


class HSTUEncoder(nn.Module):
    def __init__(self, d, n_layers, heads, dropout, maxlen, dqk=None, dv=None):
        super().__init__()
        dqk = dqk or d // heads
        dv = dv or d // heads
        self.pos = nn.Embedding(maxlen, d)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([HSTULayer(d, heads, dqk, dv, dropout, maxlen) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.d, self.maxlen = d, maxlen

    def forward(self, x, valid, ts, query_ts=None, allow=None):
        B, L, _ = x.shape
        x = x * math.sqrt(self.d) + self.pos.weight[:L].unsqueeze(0)
        x = self.drop(x) * valid.unsqueeze(-1)
        if allow is None:
            allow = causal_mask(L, x.device).unsqueeze(0) & valid.unsqueeze(1)
        allow_scaled = allow.float() / L
        rel, tb = rab_indices(ts if query_ts is None else query_ts, ts, self.maxlen)
        for layer in self.layers:
            x = layer(x, allow_scaled, rel, tb) * valid.unsqueeze(-1)
        return self.ln(x)
