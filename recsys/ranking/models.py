"""Ranking (CTR) models: DIN, DCNv2+DIN, SASRec-Rank, HSTU-Rank, OneTrans.
All share FeatureEmb (categorical user/item/ctx + target item id + behaviour history)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.nn import MLP, RMSNorm, SASRecEncoder, HSTUEncoder, causal_mask


class FeatureEmb(nn.Module):
    def __init__(self, spec, d=32, d_id=32):
        super().__init__()
        self.d, self.d_id = d, d_id
        self.item_id = nn.Embedding(spec["n_items"] + 1, d_id, padding_idx=0)
        self.action = nn.Embedding(spec["n_actions"] + 1, d_id, padding_idx=0)
        self.user_emb = nn.ModuleDict({c: nn.Embedding(n, d) for c, n in spec["user"]})
        self.item_emb = nn.ModuleDict({c: nn.Embedding(n, d) for c, n in spec["item"]})
        self.ctx_emb = nn.ModuleDict({c: nn.Embedding(n, d) for c, n in spec["ctx"]})
        self.spec = spec
        for e in list(self.user_emb.values()) + list(self.item_emb.values()) + list(self.ctx_emb.values()):
            nn.init.normal_(e.weight, std=0.02)
        nn.init.normal_(self.item_id.weight, std=0.02)

    def _stack(self, emb_dict, feats, cols):
        return torch.stack([emb_dict[c](feats[:, k]) for k, c in enumerate(cols)], 1)  # [B, F, d]

    def forward(self, b):
        uf = self._stack(self.user_emb, b["user_feat"], [c for c, _ in self.spec["user"]])
        itf = self._stack(self.item_emb, b["item_feat"], [c for c, _ in self.spec["item"]])
        cf = self._stack(self.ctx_emb, b["ctx"], [c for c, _ in self.spec["ctx"]])
        tgt_id = self.item_id(b["item"])                       # [B, d_id]
        hist = self.item_id(b["hist_item"]) + self.action(b["hist_action"])  # [B, L, d_id]
        return {"user": uf, "item": itf, "ctx": cf, "tgt_id": tgt_id, "hist": hist,
                "hist_mask": b["hist_item"] > 0}


class DINAttention(nn.Module):
    """Local activation unit of DIN (Zhou et al. 2018): weighted sum of history by relevance to target."""

    def __init__(self, d):
        super().__init__()
        self.mlp = MLP([4 * d, 64, 16, 1], act=nn.ReLU)

    def forward(self, hist, target, mask):
        t = target.unsqueeze(1).expand_as(hist)
        a = self.mlp(torch.cat([hist, t, hist - t, hist * t], -1)).squeeze(-1)  # [B, L]
        a = a.masked_fill(~mask, -1e9).softmax(-1).unsqueeze(-1)
        return (a * hist).sum(1)


class Head(nn.Module):
    def __init__(self, in_dim, hidden=(200, 80), dropout=0.1):
        super().__init__()
        self.net = MLP([in_dim, *hidden, 1], dropout)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def flat(emb):
    """Concatenate all categorical field embeddings into one [B, F*d] vector."""
    return torch.cat([emb["user"].flatten(1), emb["item"].flatten(1), emb["ctx"].flatten(1)], 1)


class DIN(nn.Module):
    def __init__(self, spec, d=32, dropout=0.1):
        super().__init__()
        self.emb = FeatureEmb(spec, d, d)
        self.attn = DINAttention(d)
        n_fields = len(spec["user"]) + len(spec["item"]) + len(spec["ctx"])
        self.head = Head(n_fields * d + 2 * d, dropout=dropout)

    def features(self, b):
        e = self.emb(b)
        interest = self.attn(e["hist"], e["tgt_id"], e["hist_mask"])
        return torch.cat([flat(e), e["tgt_id"], interest], 1)

    def forward(self, b):
        return self.head(self.features(b))

    @property
    def feature_dim(self):
        return self.head.net[0].in_features


class CrossNetV2(nn.Module):
    """DCNv2 (Wang et al. 2021) stacked cross layers: x_{l+1} = x_0 * (W_l x_l + b_l) + x_l."""

    def __init__(self, dim, n_layers=3):
        super().__init__()
        self.w = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])

    def forward(self, x0):
        x = x0
        for w in self.w:
            x = x0 * w(x) + x
        return x


class DCNv2_DIN(nn.Module):
    def __init__(self, spec, d=32, dropout=0.1, cross_layers=3):
        super().__init__()
        self.emb = FeatureEmb(spec, d, d)
        self.attn = DINAttention(d)
        n_fields = len(spec["user"]) + len(spec["item"]) + len(spec["ctx"])
        dim = n_fields * d + 2 * d
        self.cross = CrossNetV2(dim, cross_layers)
        self.deep = MLP([dim, 256, 128], dropout)
        self.head = nn.Linear(dim + 128, 1)

    def forward(self, b):
        e = self.emb(b)
        interest = self.attn(e["hist"], e["tgt_id"], e["hist_mask"])
        x = torch.cat([flat(e), e["tgt_id"], interest], 1)
        return self.head(torch.cat([self.cross(x), self.deep(x)], 1)).squeeze(-1)


class SASRecRank(nn.Module):
    def __init__(self, spec, d=32, n_layers=2, heads=1, dropout=0.1, maxlen=50):
        super().__init__()
        self.emb = FeatureEmb(spec, d, d)
        self.enc = SASRecEncoder(d, n_layers, heads, dropout, maxlen + 1)
        n_fields = len(spec["user"]) + len(spec["item"]) + len(spec["ctx"])
        self.head = Head(n_fields * d + 2 * d, dropout=dropout)

    def forward(self, b):
        e = self.emb(b)
        # append the target item as the last token; read its contextualized state
        seq = torch.cat([e["hist"], e["tgt_id"].unsqueeze(1)], 1)
        valid = torch.cat([e["hist_mask"], torch.ones(len(seq), 1, dtype=torch.bool)], 1)
        h = self.enc(seq, valid)[:, -1]
        return self.head(torch.cat([flat(e), e["tgt_id"], h], 1))


class HSTURank(nn.Module):
    def __init__(self, spec, d=32, n_layers=2, heads=2, dropout=0.1, maxlen=50):
        super().__init__()
        self.emb = FeatureEmb(spec, d, d)
        self.enc = HSTUEncoder(d, n_layers, heads, dropout, maxlen + 1)
        n_fields = len(spec["user"]) + len(spec["item"]) + len(spec["ctx"])
        self.head = Head(n_fields * d + 2 * d, dropout=dropout)

    def forward(self, b):
        e = self.emb(b)
        seq = torch.cat([e["hist"], e["tgt_id"].unsqueeze(1)], 1)
        valid = torch.cat([e["hist_mask"], torch.ones(len(seq), 1, dtype=torch.bool)], 1)
        ts = torch.arange(seq.size(1)).unsqueeze(0).expand(len(seq), -1)  # positional time (no real ts here)
        h = self.enc(seq, valid, ts)[:, -1]
        return self.head(torch.cat([flat(e), e["tgt_id"], h], 1))


# ----------------------------------------------------------------------------- OneTrans
class OneTransBlock(nn.Module):
    """Mixed-parameterization causal Transformer block (Zhang et al. WWW'26):
    S-tokens share one QKV/FFN; each NS-token gets its own. RMSNorm pre-norm."""

    def __init__(self, d, n_ns, heads, dropout):
        super().__init__()
        self.d, self.h, self.n_ns = d, heads, n_ns
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv_s = nn.Linear(d, 3 * d)
        self.qkv_ns = nn.Linear(d, 3 * d * n_ns)  # token-specific, applied per NS position
        self.o = nn.Linear(d, d)
        self.ffn_s = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.ffn_ns = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
                                     for _ in range(n_ns)])
        self.drop = nn.Dropout(dropout)

    def _qkv(self, x, n_s):
        B, L, d = x.shape
        q = torch.empty(B, L, d, device=x.device)
        k = torch.empty_like(q); v = torch.empty_like(q)
        qs, ks, vs = self.qkv_s(x[:, :n_s]).chunk(3, -1)
        q[:, :n_s], k[:, :n_s], v[:, :n_s] = qs, ks, vs
        if self.n_ns:
            w = self.qkv_ns.weight.view(self.n_ns, 3 * d, d)
            bns = self.qkv_ns.bias.view(self.n_ns, 3 * d)
            xns = x[:, n_s:]                                    # [B, n_ns, d]
            out = torch.einsum("bnd,ned->bne", xns, w) + bns    # [B, n_ns, 3d]
            qn, kn, vn = out.chunk(3, -1)
            q[:, n_s:], k[:, n_s:], v[:, n_s:] = qn, kn, vn
        return q, k, v

    def forward(self, x, n_s, n_query, allow):
        B, L, d = x.shape
        xn = self.norm1(x)
        q, k, v = self._qkv(xn, n_s)
        q = q[:, -n_query:]                                    # pyramid: only the last n_query tokens query
        sh = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=allow[:, -n_query:].unsqueeze(1))
        a = self.o(a.transpose(1, 2).reshape(B, n_query, d))
        x = x[:, -n_query:] + a
        # mixed FFN on the (possibly shrunk) sequence: S positions vs NS positions
        xn2 = self.norm2(x)
        n_s_q = max(0, n_query - self.n_ns)
        parts = [self.ffn_s(xn2[:, :n_s_q])] if n_s_q else []
        for j in range(self.n_ns):
            parts.append(self.ffn_ns[j](xn2[:, n_s_q + j:n_s_q + j + 1]))
        return x + torch.cat(parts, 1)


class OneTrans(nn.Module):
    """Unified tokenizer (S behaviour tokens + grouped NS feature tokens) + stacked mixed causal blocks
    with a pyramid query schedule that shrinks S down to the NS tokens; NS outputs feed the CTR head."""

    def __init__(self, spec, d=32, n_layers=3, heads=2, dropout=0.1, maxlen=50):
        super().__init__()
        self.emb = FeatureEmb(spec, d, d)
        self.d, self.maxlen = d, maxlen
        # NS groups: one token per field for item+ctx (heterogeneous), pooled user token, target-id token
        self.n_user = len(spec["user"]); self.n_item = len(spec["item"]); self.n_ctx = len(spec["ctx"])
        self.n_ns = 1 + self.n_item + self.n_ctx + 1  # [user_pool, item fields, ctx fields, target_id]
        self.sep = nn.Parameter(torch.zeros(1, 1, d))
        self.spos = nn.Embedding(maxlen + 2, d)
        self.user_proj = nn.Linear(self.n_user * d, d)
        self.ns_type = nn.Parameter(torch.zeros(self.n_ns, d))
        n_s_max = maxlen
        # heuristic pyramid: linearly shrink S queries from maxlen to 0 across layers (top layer keeps only NS)
        self.query_s = [int(round(n_s_max * (1 - i / n_layers))) for i in range(1, n_layers + 1)]
        self.blocks = nn.ModuleList([OneTransBlock(d, self.n_ns, heads, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = Head(self.n_ns * d, dropout=dropout)
        nn.init.normal_(self.ns_type, std=0.02); nn.init.normal_(self.sep, std=0.02)

    def forward(self, b):
        e = self.emb(b)
        B = e["tgt_id"].size(0)
        L = e["hist"].size(1)
        s = e["hist"] + self.spos.weight[:L].unsqueeze(0)                 # S-tokens [B, L, d]
        s_mask = e["hist_mask"]
        user_tok = self.user_proj(e["user"].flatten(1)).unsqueeze(1)
        ns = torch.cat([user_tok, e["item"], e["ctx"], e["tgt_id"].unsqueeze(1)], 1)  # [B, n_ns, d]
        ns = ns + self.ns_type.unsqueeze(0)
        x = torch.cat([s, ns], 1)                                        # [B, L+n_ns, d]
        full = L + self.n_ns
        # base causal mask over the full sequence (True = may attend); key column for a padded S token is off
        base = causal_mask(full, x.device).clone()
        base[:, :L] &= s_mask[:1].new_ones(1)  # placeholder; real per-sample padding applied below
        base = base.unsqueeze(0).expand(B, -1, -1).clone()
        base[:, :, :L] &= s_mask.unsqueeze(1)                            # padded S keys masked for every query
        base = base | torch.eye(full, dtype=torch.bool, device=x.device).unsqueeze(0)
        cur = full
        for blk, qs in zip(self.blocks, self.query_s):
            n_query = min(qs + self.n_ns, cur)
            n_s = cur - self.n_ns
            allow = base[:, full - cur:, full - cur:]                    # suffix of the original mask
            x = blk(x, n_s, n_query, allow)
            cur = n_query
        ns_out = self.norm(x[:, -self.n_ns:])
        return self.head(ns_out.flatten(1))


MODELS = {"din": DIN, "dcn_din": DCNv2_DIN, "sasrec": SASRecRank, "hstu": HSTURank, "onetrans": OneTrans}
