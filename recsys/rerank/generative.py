"""Generative slate re-rankers: Seq2Slate (pointer net + REINFORCE) and OneTrans-GSR."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.nn import RMSNorm
from recsys.metrics import rerank_metrics
from recsys.rerank.models import eval_perms
from recsys.utils import Timer, log


def slate_reward(perm, labels, extra=None, weights=None):
    """Discounted-cumulative-click reward of a generated slate (position-discounted clicks)."""
    disc = 1.0 / torch.log2(torch.arange(perm.size(1), dtype=torch.float32) + 2)
    r = (torch.gather(labels, 1, perm) * disc).sum(1)
    if extra and weights:
        for c, w in weights.items():
            r = r + w * (torch.gather(extra[c], 1, perm) * disc).sum(1)
    return r


# ============================================================================= Seq2Slate
class Seq2Slate(nn.Module):
    """Pointer network (Bello et al. 2018): bi-GRU encoder over candidates, GRU decoder that points to the
    next item with additive (Bahdanau) attention over the still-available candidates."""

    def __init__(self, in_dim, d=64):
        super().__init__()
        self.inp = nn.Linear(in_dim + 1, d)
        self.enc = nn.GRU(d, d, batch_first=True, bidirectional=True)
        self.dec = nn.GRUCell(2 * d, 2 * d)
        self.Wq = nn.Linear(2 * d, d)
        self.Wk = nn.Linear(2 * d, d)
        self.v = nn.Linear(d, 1)
        self.d = d

    def encode(self, feat, base):
        enc, _ = self.enc(self.inp(torch.cat([feat, base.unsqueeze(-1)], -1)))
        return enc  # [n, L, 2d]

    def step(self, enc, h, avail):
        scores = self.v(torch.tanh(self.Wk(enc) + self.Wq(h).unsqueeze(1))).squeeze(-1)
        return scores.masked_fill(~avail, -1e9)

    def rollout(self, feat, base, greedy=False):
        enc = self.encode(feat, base)
        n, L, _ = enc.shape
        h = enc.mean(1)
        inp = torch.zeros(n, 2 * self.d)
        avail = torch.ones(n, L, dtype=torch.bool)
        perm, logps = [], []
        for t in range(L):
            h = self.dec(inp, h)
            logit = self.step(enc, h, avail)
            logp = F.log_softmax(logit, -1)
            pick = logp.argmax(-1) if greedy else torch.distributions.Categorical(logits=logit).sample()
            logps.append(logp.gather(1, pick.unsqueeze(1)).squeeze(1))
            avail = avail.clone(); avail[torch.arange(n), pick] = False
            inp = enc[torch.arange(n), pick]
            perm.append(pick)
        return torch.stack(perm, 1), torch.stack(logps, 1).sum(1)


def run_seq2slate(data, args):
    cfg = dict(lr=1e-3, batch_size=256, max_epochs=40, patience=5, d=64, entropy=0.01, sup_warmup=3)
    cfg.update(args)
    m = Seq2Slate(data.feature_dim, cfg["d"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(0)
    tr, va, te = data.slates[0], data.slates[1], data.slates[2]
    w = {c: 0.5 for c in data.extra_labels()}

    def perm_fn(sl):
        m.eval()
        with torch.no_grad():
            return m.rollout(sl["feat"], sl["base_score"], greedy=True)[0].numpy()

    best, best_state, bad, t = -1, None, 0, Timer()
    for ep in range(1, cfg["max_epochs"] + 1):
        m.train()
        idx = rng.permutation(len(tr["label"]))
        tot = 0.0
        for b in range(0, len(idx), cfg["batch_size"]):
            s = idx[b:b + cfg["batch_size"]]
            feat, base, lab = tr["feat"][s], tr["base_score"][s], tr["label"][s]
            ex = {c: tr[c][s] for c in data.extra_labels()}
            if ep <= cfg["sup_warmup"]:
                # supervised warm-up: imitate a click-first ordering (teacher permutation)
                teacher = (lab + 1e-3 * base).argsort(1, descending=True)
                enc = m.encode(feat, base); h = enc.mean(1); inp = torch.zeros(len(s), 2 * cfg["d"])
                avail = torch.ones_like(lab, dtype=torch.bool); loss = 0.0
                for ti in range(lab.size(1)):
                    h = m.dec(inp, h); logit = m.step(enc, h, avail); tgt = teacher[:, ti]
                    loss = loss + F.cross_entropy(logit, tgt)
                    avail = avail.clone(); avail[torch.arange(len(s)), tgt] = False
                    inp = enc[torch.arange(len(s)), tgt]
                loss = loss / lab.size(1)
            else:  # REINFORCE with greedy self-critic baseline
                perm, logp = m.rollout(feat, base)
                with torch.no_grad():
                    gperm, _ = m.rollout(feat, base, greedy=True)
                    adv = slate_reward(perm, lab, ex, w) - slate_reward(gperm, lab, ex, w)
                ent = -(logp).mean()
                loss = -(adv.detach() * logp).mean() - cfg["entropy"] * ent
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tot += float(loss) * len(s)
        mv = rerank_metrics(perm_fn(va), va["label"].numpy())
        if mv["NDCG@5"] > best:
            best, best_state, bad = mv["NDCG@5"], copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"] and ep > cfg["sup_warmup"]:
                break
        if ep % 5 == 0 or ep == 1 or ep == cfg["sup_warmup"]:
            log(f"[Seq2Slate] ep{ep} loss={tot/len(tr['label']):.4f} valid NDCG@5={mv['NDCG@5']:.4f} ({t():.0f}s)")
    m.load_state_dict(best_state)
    cfg.update(epochs_run=ep, params=sum(p.numel() for p in m.parameters()))
    return eval_perms(perm_fn, va, data.extra_labels()), eval_perms(perm_fn, te, data.extra_labels()), cfg


# ============================================================================= OneTrans-GSR
class GSRBackbone(nn.Module):
    """Causal Transformer of OneTrans blocks over candidate tokens (feature-projected). Shared by the
    reward model and the decoder; parameters are separate per the paper."""

    def __init__(self, in_dim, d=64, layers=2, heads=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim + 1, d)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "n1": RMSNorm(d), "n2": RMSNorm(d),
            "qkv": nn.Linear(d, 3 * d), "o": nn.Linear(d, d),
            "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))}) for _ in range(layers)])
        self.h, self.d = heads, d

    def tok(self, feat, base):
        return self.inp(torch.cat([feat, base.unsqueeze(-1)], -1))

    def forward(self, x, allow):
        B, L, d = x.shape
        for blk in self.blocks:
            xn = blk["n1"](x)
            q, k, v = blk["qkv"](xn).chunk(3, -1)
            sh = lambda t: t.view(B, L, self.h, d // self.h).transpose(1, 2)
            a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=allow.unsqueeze(1))
            x = x + blk["o"](a.transpose(1, 2).reshape(B, L, d))
            x = x + blk["ff"](blk["n2"](x))
        return x


class SlateRewardModel(nn.Module):
    """Scores a complete slate in exposure order. Causal attention + terminal EOS readout (Eq. 3-4):
    EOS attends to the whole slate; per-item auxiliary pointwise head. Multi-objective logits."""

    def __init__(self, in_dim, objectives, d=64, layers=2, heads=2):
        super().__init__()
        self.bb = GSRBackbone(in_dim, d, layers, heads)
        self.eos = nn.Parameter(torch.zeros(1, 1, d))
        self.head = nn.Linear(d, len(objectives))      # list-level logits (EOS readout)
        self.point = nn.Linear(d, len(objectives))     # per-item auxiliary head
        self.obj = objectives
        nn.init.normal_(self.eos, std=0.02)

    def forward(self, feat, base, perm):
        B, L = perm.shape
        tok = self.bb.tok(feat, base)
        tok = torch.gather(tok, 1, perm.unsqueeze(-1).expand(-1, -1, tok.size(-1)))  # exposure order
        x = torch.cat([tok, self.eos.expand(B, -1, -1)], 1)
        allow = torch.ones(L + 1, L + 1, dtype=torch.bool, device=x.device).tril().unsqueeze(0).expand(B, -1, -1)
        h = self.bb(x, allow)
        return self.head(h[:, -1]), self.point(h[:, :-1])   # [B, O], [B, L, O]


def train_reward_model(data, obj_cols, cfg):
    """Weighted-logistic-regression slate head + pointwise aux head (Eq. 4, Eq. 6 simplified)."""
    rm = SlateRewardModel(data.feature_dim, obj_cols, cfg["d"], cfg["rm_layers"], cfg["heads"])
    opt = torch.optim.Adam(rm.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(0)
    tr, va = data.slates[0], data.slates[1]

    def obj_tensors(sl):
        cols = []
        for c in obj_cols:
            cols.append(sl["label"] if c == "click" else sl[c])
        return torch.stack(cols, -1)  # [n, L, O]

    tr_obj, va_obj = obj_tensors(tr), obj_tensors(va)
    ident = torch.arange(tr["label"].size(1)).unsqueeze(0)
    t = Timer()
    for ep in range(1, cfg["rm_epochs"] + 1):
        rm.train()
        tot = 0.0
        for idx in [rng.permutation(len(tr["label"]))[b:b + cfg["batch_size"]]
                    for b in range(0, len(tr["label"]), cfg["batch_size"])]:
            perm = ident.expand(len(idx), -1)                  # logged exposure order
            lg, pt = rm(tr["feat"][idx], tr["base_score"][idx], perm)
            o = tr_obj[idx]
            list_y = (o.sum(1) > 0).float()
            w = torch.where(list_y > 0, o.sum(1).clamp(min=1), torch.ones_like(list_y))  # WLR weight
            loss = (w * F.binary_cross_entropy_with_logits(lg, list_y, reduction="none")).mean()
            loss = loss + F.binary_cross_entropy_with_logits(pt, o).mean()  # pointwise aux
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == 1:
            rm.eval()
            with torch.no_grad():
                lg, _ = rm(va["feat"], va["base_score"], torch.arange(va["label"].size(1)).unsqueeze(0).expand(len(va["label"]), -1))
                from sklearn.metrics import roc_auc_score
                yl = (va_obj[..., 0].sum(1) > 0).numpy()
                auc = roc_auc_score(yl, lg[:, 0].numpy()) if 0 < yl.sum() < len(yl) else float("nan")
            log(f"[GSR reward] ep{ep} loss={tot/len(tr['label']):.4f} ListClick AUC={auc:.4f} ({t():.0f}s)")
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    return rm


class GSRDecoder(nn.Module):
    """Autoregressive decoder (Sec 5.2): prefill candidate tokens with a block-causal mask, then select the
    next item by cos(h_{t-1}, sg(e_i))/tau over the available candidates (Eq. 8, stop-grad on candidate vec)."""

    def __init__(self, in_dim, d=64, layers=2, heads=2, dropout=0.1):
        super().__init__()
        self.bb = GSRBackbone(in_dim, d, layers, heads, dropout)
        self.sep = nn.Parameter(torch.zeros(1, 1, d))
        self.tau = nn.Parameter(torch.tensor(2.0))  # 1/tau = min(exp(.),100), CLIP-style
        nn.init.normal_(self.sep, std=0.02)

    def prefill(self, feat, base):
        self.cand = self.bb.tok(feat, base)                    # [B, N, d] candidate embeddings (input path)
        B, N, d = self.cand.shape
        allow = torch.ones(N, N, dtype=torch.bool, device=feat.device).unsqueeze(0).expand(B, -1, -1)  # bidir. prefill
        self.ctx = self.bb(self.cand, allow)                   # contextualised candidates
        self.state0 = self.sep.expand(B, -1, -1).squeeze(1) + self.ctx.mean(1)
        return B, N

    def scores(self, h, avail):
        inv_tau = torch.clamp(torch.exp(self.tau), max=100.0)
        e = F.normalize(self.cand.detach(), dim=-1)            # stop-gradient on candidate vector (output path)
        s = (F.normalize(h, dim=-1).unsqueeze(1) * e).sum(-1) * inv_tau
        return s.masked_fill(~avail, -1e9)

    def rollout(self, feat, base, greedy=False, temperature=1.0):
        B, N = self.prefill(feat, base)
        h = self.state0
        avail = torch.ones(B, N, dtype=torch.bool, device=feat.device)
        perm, logps = [], []
        for t in range(N):
            logit = self.scores(h, avail)
            logp = F.log_softmax(logit, -1)
            if greedy:
                pick = logp.argmax(-1)
            else:
                pick = torch.distributions.Categorical(logits=logit / temperature).sample()
            logps.append(logp.gather(1, pick.unsqueeze(1)).squeeze(1))
            avail = avail.clone(); avail[torch.arange(B), pick] = False
            h = h + self.ctx[torch.arange(B), pick]            # append selected item to the state
            perm.append(pick)
        return torch.stack(perm, 1), torch.stack(logps, 1)

    def logp_of(self, feat, base, perm):
        B, N = self.prefill(feat, base)
        h = self.state0
        avail = torch.ones(B, N, dtype=torch.bool, device=feat.device)
        logps = []
        for t in range(perm.size(1)):
            logp = F.log_softmax(self.scores(h, avail), -1)
            pick = perm[:, t]
            logps.append(logp.gather(1, pick.unsqueeze(1)).squeeze(1))
            avail = avail.clone(); avail[torch.arange(B), pick] = False
            h = h + self.ctx[torch.arange(B), pick]
        return torch.stack(logps, 1)


def gmr_advantage(rewards, weights, eps=1e-4):
    """Geometric-Mean Reward (Eq. 13-15): min-max normalise each objective within the group, floor,
    weighted geometric mean, then standardise. rewards: [G, O] for one request group."""
    mn = rewards.min(0, keepdim=True).values
    mx = rewards.max(0, keepdim=True).values
    norm = ((rewards - mn) / (mx - mn + 1e-8)).clamp(min=eps)
    w = torch.as_tensor(weights)
    r = (norm.log() * w).sum(1).exp()                          # weighted geometric mean
    return (r - r.mean()) / (r.std() + 1e-8)


def run_onetrans_gsr(data, args):
    cfg = dict(d=64, rm_layers=2, heads=2, lr=1e-3, batch_size=128, rm_epochs=20,
               G_train=8, G_serve=16, pt_epochs=30, sup_epochs=5, kl=0.01, clip=0.2, patience=5,
               lr_policy=3e-4, temperature=1.0)
    cfg.update(args)
    obj_cols = ["click"] + data.extra_labels()
    weights = [0.6] + [0.4 / max(1, len(data.extra_labels()))] * len(data.extra_labels())
    log(f"GSR objectives={obj_cols} weights={weights}")
    rm = train_reward_model(data, obj_cols, cfg)

    dec_kw = dict(in_dim=data.feature_dim, d=cfg["d"], layers=cfg["rm_layers"], heads=cfg["heads"])
    dec = GSRDecoder(**dec_kw)
    opt = torch.optim.Adam(dec.parameters(), lr=cfg["lr_policy"])
    rng = np.random.default_rng(0)
    tr, va, te = data.slates[0], data.slates[1], data.slates[2]

    @torch.no_grad()
    def perm_fn(sl):
        dec.eval()
        best_perm, best_lp = None, None
        for g in range(cfg["G_serve"]):
            perm, logp = dec.rollout(sl["feat"], sl["base_score"], greedy=(g == 0))
            lp = logp.sum(1)
            if best_lp is None:
                best_perm, best_lp = perm, lp
            else:
                take = lp > best_lp
                best_perm = torch.where(take.unsqueeze(1), perm, best_perm)
                best_lp = torch.where(take, lp, best_lp)
        return best_perm.numpy()

    @torch.no_grad()
    def rm_scores(feat, base, perm):
        lg, _ = rm(feat, base, perm)
        return lg  # [B, O] list-level logits -> reward via exp handled in gmr (monotone)

    # Stage 2: supervised pretrain decoder to imitate a click-first ordering of each slate
    t = Timer()
    for ep in range(1, cfg["sup_epochs"] + 1):
        dec.train(); tot = 0.0
        for idx in [rng.permutation(len(tr["label"]))[b:b + cfg["batch_size"]]
                    for b in range(0, len(tr["label"]), cfg["batch_size"])]:
            feat, base, lab = tr["feat"][idx], tr["base_score"][idx], tr["label"][idx]
            teacher = (lab + 1e-3 * base).argsort(1, descending=True)
            logp = dec.logp_of(feat, base, teacher)
            loss = -logp.mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(dec.parameters(), 1.0); opt.step()
            tot += loss.item() * len(idx)
        log(f"[GSR decoder sup] ep{ep} nll={tot/len(tr['label']):.4f} ({t():.0f}s)")
    ref = GSRDecoder(**dec_kw)                                  # frozen reference for KL (sd copy; dec caches
    ref.load_state_dict(dec.state_dict())                       # non-leaf tensors so cannot be deepcopied)
    for p in ref.parameters():
        p.requires_grad_(False)

    # Stage 3: GMR-PO post-training
    best, best_state, bad = rerank_metrics(perm_fn(va), va["label"].numpy())["NDCG@5"], copy.deepcopy(dec.state_dict()), 0
    log(f"[GSR] after sup: valid NDCG@5={best:.4f}")
    G = cfg["G_train"]
    for ep in range(1, cfg["pt_epochs"] + 1):
        dec.train(); tot = 0.0
        for idx in [rng.permutation(len(tr["label"]))[b:b + cfg["batch_size"]]
                    for b in range(0, len(tr["label"]), cfg["batch_size"])]:
            B = len(idx)
            feat = tr["feat"][idx].repeat_interleave(G, 0)
            base = tr["base_score"][idx].repeat_interleave(G, 0)
            with torch.no_grad():
                perm, _ = dec.rollout(feat, base, temperature=cfg["temperature"])
                rew = rm_scores(feat, base, perm).view(B, G, -1)
                adv = torch.stack([gmr_advantage(rew[i], weights) for i in range(B)]).view(B * G)
                refi = ref.logp_of(feat, base, perm).sum(1)
            logp = dec.logp_of(feat, base, perm)
            old = logp.sum(1).detach()
            ratio = (logp.sum(1) - old).exp()                  # == 1 at the sampling point (single step)
            surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv)
            kl = (logp.sum(1) - refi)                           # KL(theta||ref) estimate
            loss = -(surr - cfg["kl"] * kl).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(dec.parameters(), 1.0); opt.step()
            tot += loss.item() * B
        mv = rerank_metrics(perm_fn(va), va["label"].numpy())["NDCG@5"]
        if mv > best:
            best, best_state, bad = mv, copy.deepcopy(dec.state_dict()), 0
        else:
            bad += 1
        if ep % 3 == 0 or ep == 1:
            log(f"[GSR GMR-PO] ep{ep} loss={tot/len(tr['label']):.4f} valid NDCG@5={mv:.4f} best={best:.4f} ({t():.0f}s)")
        if bad >= cfg["patience"]:
            break
    dec.load_state_dict(best_state)
    cfg.update(objectives=obj_cols, obj_weights=weights, epochs_run=ep,
               params=sum(p.numel() for p in dec.parameters()) + sum(p.numel() for p in rm.parameters()),
               inv_tau=float(torch.clamp(torch.exp(dec.tau), max=100).item()))
    return eval_perms(perm_fn, va, data.extra_labels()), eval_perms(perm_fn, te, data.extra_labels()), cfg
