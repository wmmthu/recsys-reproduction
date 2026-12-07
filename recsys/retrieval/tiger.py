"""TIGER: generative retrieval with semantic IDs (Rajput et al., NeurIPS'23).

1. item content embedding  (paper: Sentence-T5 on title/brand/category/price. Here: TF-IDF + SVD of the same
   text fields since no pretrained text encoder can be downloaded; KuaiRand has no text -> statistics/categorical
   feature vector)
2. RQ-VAE (3 levels x 256 codes, k-means init, beta=0.25) -> (c1, c2, c3) + collision token c4
3. Transformer encoder-decoder over semantic-ID tokens (+ hashed user token), next-item semantic ID generation
4. beam search constrained to valid semantic IDs (prefix trie)
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from recsys.metrics import retrieval_metrics
from recsys.utils import Timer, log, pad_left

# ----------------------------------------------------------------------------- 1. content embeddings


def content_embeddings(data, dim=256):
    items = data.items
    if "text" in items.columns:
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True,
                            stop_words="english").fit_transform(items.text.fillna(""))
        Z = TruncatedSVD(dim, random_state=0).fit_transform(X)
    else:  # KuaiRand: log statistics + categorical one-hots
        dense = items[[c for c in items.columns if c.endswith(("cnt", "num", "duration", "progress", "counts"))]]
        dense = StandardScaler().fit_transform(dense.fillna(0).to_numpy(np.float32))
        cats = items[["video_type", "upload_type", "music_type", "tag1", "dur_bucket", "upload_age"]]
        oh = OneHotEncoder(handle_unknown="ignore").fit_transform(cats).toarray()
        X = np.hstack([dense, oh * 2.0])
        Z = TruncatedSVD(min(dim, X.shape[1] - 1), random_state=0).fit_transform(X)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return torch.as_tensor(Z, dtype=torch.float32)


# ----------------------------------------------------------------------------- 2. RQ-VAE
class EMAQuantizer(nn.Module):
    """One residual-quantization level with EMA codebook updates and dead-code restart (SoundStream/VQ-VAE-2),
    which avoids the codebook collapse that joint-SGD VQ suffers on small data."""

    def __init__(self, K, latent, decay=0.99, eps=1e-5, restart_after=50):
        super().__init__()
        self.decay, self.eps, self.restart_after = decay, eps, restart_after
        self.register_buffer("embed", torch.randn(K, latent) * 0.1)
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("embed_avg", self.embed.clone())
        self.register_buffer("stale", torch.zeros(K))

    def forward(self, r):
        idx = torch.cdist(r, self.embed).argmin(1)
        e = self.embed[idx]
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx, self.embed.size(0)).type_as(r)
                n = oh.sum(0)
                self.cluster_size.mul_(self.decay).add_(n, alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(oh.T @ r, alpha=1 - self.decay)
                total = self.cluster_size.sum()
                cs = (self.cluster_size + self.eps) / (total + self.embed.size(0) * self.eps) * total
                self.embed.copy_(self.embed_avg / cs.unsqueeze(1))
                self.stale = torch.where(n > 0, torch.zeros_like(self.stale), self.stale + 1)
                dead = self.stale > self.restart_after
                if dead.any():  # reset dead codes to random current encoder outputs
                    pick = r[torch.randint(0, len(r), (int(dead.sum()),))]
                    self.embed[dead] = pick
                    self.embed_avg[dead] = pick
                    self.cluster_size[dead] = 1.0
                    self.stale[dead] = 0
        commit = F.mse_loss(r, e.detach())
        return idx, r + (e - r).detach(), commit  # straight-through


class RQVAE(nn.Module):
    def __init__(self, in_dim, latent=32, hidden=(512, 256, 128), levels=3, codebook=256, beta=0.25):
        super().__init__()
        dims = [in_dim, *hidden, latent]
        enc, dec = [], []
        for i in range(len(dims) - 1):
            enc += [nn.Linear(dims[i], dims[i + 1])] + ([nn.ReLU()] if i < len(dims) - 2 else [])
        rd = dims[::-1]
        for i in range(len(rd) - 1):
            dec += [nn.Linear(rd[i], rd[i + 1])] + ([nn.ReLU()] if i < len(rd) - 2 else [])
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        self.levels = nn.ModuleList([EMAQuantizer(codebook, latent) for _ in range(levels)])
        self.beta = beta

    @torch.no_grad()
    def kmeans_init(self, x, iters=30):
        r = self.enc(x)
        for lvl in self.levels:
            K = lvl.embed.size(0)
            c = r[torch.randperm(len(r))[:K]].clone()
            for _ in range(iters):
                a = torch.cdist(r, c).argmin(1)
                for k in range(K):
                    m = a == k
                    if m.any():
                        c[k] = r[m].mean(0)
            lvl.embed.copy_(c); lvl.embed_avg.copy_(c); lvl.cluster_size.fill_(1.0)
            r = r - c[torch.cdist(r, c).argmin(1)]

    def quantize(self, z):
        codes, q, commit, r = [], torch.zeros_like(z), 0.0, z
        for lvl in self.levels:
            idx, e_st, c = lvl(r)
            codes.append(idx)
            q = q + e_st
            commit = commit + c
            r = r - e_st.detach()
        return torch.stack(codes, 1), q, commit

    def forward(self, x):
        z = self.enc(x)
        codes, q, commit = self.quantize(z)
        return F.mse_loss(self.dec(q), x) + self.beta * commit, codes


def semantic_ids(emb, levels=3, codebook=256, epochs=3000, seed=0):
    torch.manual_seed(seed)
    m = RQVAE(emb.size(1), levels=levels, codebook=codebook)
    m.kmeans_init(emb)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(emb))
        for b in range(0, len(emb), 1024):
            loss, _ = m(emb[perm[b:b + 1024]])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 500 == 0:
            with torch.no_grad():
                _, codes = m(emb)
            uniq = len({tuple(c) for c in codes.tolist()})
            log(f"RQ-VAE ep{ep + 1} loss={loss.item():.4f} unique prefixes={uniq}/{len(emb)} "
                f"used codes/level={[int(codes[:, l].unique().numel()) for l in range(levels)]}")
    with torch.no_grad():
        _, codes = m(emb)
    codes = codes.numpy()
    # collision token: rank of the item among items sharing the same prefix
    last = np.zeros(len(codes), np.int64)
    seen = {}
    for i, c in enumerate(map(tuple, codes)):
        last[i] = seen.get(c, 0)
        seen[c] = last[i] + 1
    return np.hstack([codes, last[:, None]])


# ----------------------------------------------------------------------------- 3. seq2seq model
class TigerModel(nn.Module):
    def __init__(self, level_sizes, n_user_tokens=2000, d=128, heads=4, ff=1024, n_enc=4, n_dec=4, dropout=0.1,
                 max_items=20):
        super().__init__()
        self.level_sizes = level_sizes
        self.offsets = np.r_[0, np.cumsum(level_sizes)][:-1]
        self.n_code_tokens = int(sum(level_sizes))
        self.PAD, self.BOS = 0, 1
        self.code_base = 2
        self.user_base = 2 + self.n_code_tokens
        V = self.user_base + n_user_tokens
        self.n_user_tokens = n_user_tokens
        self.tok = nn.Embedding(V, d, padding_idx=0)
        self.enc_pos = nn.Embedding(max_items * len(level_sizes) + 1, d)
        self.dec_pos = nn.Embedding(len(level_sizes) + 1, d)
        self.tf = nn.Transformer(d, heads, n_enc, n_dec, ff, dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, self.n_code_tokens)
        self.L = len(level_sizes)

    def encode(self, src):
        pos = torch.arange(src.size(1)).unsqueeze(0)
        return self.tf.encoder(self.tok(src) + self.enc_pos(pos), src_key_padding_mask=src == self.PAD), src == self.PAD

    def decode(self, tgt_in, mem, mem_pad):
        T = tgt_in.size(1)
        x = self.tok(tgt_in) + self.dec_pos(torch.arange(T).unsqueeze(0))
        mask = torch.triu(torch.full((T, T), float("-inf")), 1)
        return self.out(self.tf.decoder(x, mem, tgt_mask=mask, memory_key_padding_mask=mem_pad))


class TigerData:
    def __init__(self, data, sid, n_user_tokens, max_items):
        self.data, self.max_items = data, max_items
        self.L = sid.shape[1]
        self.level_sizes = [int(sid[:, l].max()) + 1 for l in range(self.L)]
        off = np.r_[0, np.cumsum(self.level_sizes)][:-1]
        self.tokens = np.zeros((data.n_items + 1, self.L), np.int64)  # item -> global token ids
        self.tokens[1:] = sid + off + 2
        self.sid = sid
        self.n_user_tokens = n_user_tokens
        rng = np.random.default_rng(0)
        self.user_tok = np.r_[0, rng.integers(0, n_user_tokens, data.n_users)]

    def src(self, users, hists, user_base):
        flat = [self.tokens[h[-self.max_items:]].reshape(-1) for h in hists]
        src = pad_left(flat, self.max_items * self.L)
        ut = (self.user_tok[users] + user_base).reshape(-1, 1)
        return torch.as_tensor(np.hstack([ut, src]))


class Trie:
    """Prefix trie over valid semantic IDs, as dense tables for batched constrained beam search."""

    def __init__(self, sid, level_sizes):
        self.L = sid.shape[1]
        self.masks, self.child = [], []
        prefix_ids = np.zeros(len(sid), np.int64)  # all items share the empty prefix (id 0)
        n_prefix = 1
        for l in range(self.L):
            mask = np.zeros((n_prefix, level_sizes[l]), bool)
            mask[prefix_ids, sid[:, l]] = True
            keys = prefix_ids * level_sizes[l] + sid[:, l]
            uniq, new_ids = np.unique(keys, return_inverse=True)
            child = np.full((n_prefix, level_sizes[l]), -1, np.int64)
            child[uniq // level_sizes[l], uniq % level_sizes[l]] = np.arange(len(uniq))
            self.masks.append(torch.as_tensor(mask)); self.child.append(torch.as_tensor(child))
            prefix_ids, n_prefix = new_ids, len(uniq)
        self.leaf_item = torch.full((n_prefix,), -1, dtype=torch.long)
        self.leaf_item[torch.as_tensor(prefix_ids)] = torch.arange(1, len(sid) + 1)


@torch.no_grad()
def beam_search(model, td, trie, users, hists, beam):
    model.eval()
    src = td.src(users, hists, model.user_base)
    mem, pad = model.encode(src)
    B = len(users)
    off = model.offsets
    # step 0
    tgt = torch.full((B, 1), model.BOS)
    lp = F.log_softmax(model.decode(tgt, mem, pad)[:, -1, off[0]:off[0] + td.level_sizes[0]], -1)
    lp = lp.masked_fill(~trie.masks[0][0].unsqueeze(0), -1e9)
    k = min(beam, int(trie.masks[0][0].sum()))
    score, tok = lp.topk(k, -1)
    prefix = trie.child[0][0][tok]  # [B, k]
    seqs = (tok + off[0] + model.code_base).unsqueeze(-1)
    for l in range(1, td.L):
        kb = seqs.size(1)
        memr = mem.repeat_interleave(kb, 0); padr = pad.repeat_interleave(kb, 0)
        tin = torch.cat([torch.full((B * kb, 1), model.BOS), seqs.view(B * kb, -1)], 1)
        lp = F.log_softmax(model.decode(tin, memr, padr)[:, -1, off[l]:off[l] + td.level_sizes[l]], -1).view(B, kb, -1)
        valid = trie.masks[l][prefix.clamp(min=0)] & (prefix >= 0).unsqueeze(-1)
        tot = (score.unsqueeze(-1) + lp).masked_fill(~valid, -1e9).view(B, -1)
        k = min(beam, tot.size(1))
        score, flat = tot.topk(k, -1)
        bi, ti = flat // td.level_sizes[l], flat % td.level_sizes[l]
        prev = prefix.gather(1, bi)
        prefix = torch.where(score > -1e8, trie.child[l][prev.clamp(min=0), ti], torch.full_like(prev, -1))
        seqs = torch.cat([seqs.gather(1, bi.unsqueeze(-1).expand(-1, -1, seqs.size(2))),
                          (ti + off[l] + model.code_base).unsqueeze(-1)], -1)
    items = torch.where(prefix >= 0, trie.leaf_item[prefix.clamp(min=0)], torch.full_like(prefix, -1))
    return items, score


def evaluate_tiger(model, td, trie, data, split, beam, users=None, batch_size=128, ks=(5, 10, 20, 50)):
    users = data.users if users is None else users
    ranks = []
    for b in range(0, len(users), batch_size):
        ub = users[b:b + batch_size]
        seqs, tss, tgt, _ = data.split_inputs(ub, split)
        items, _ = beam_search(model, td, trie, ub, seqs, beam)
        for row, s, t in zip(items.numpy(), seqs, tgt):
            hist = set(s.tolist())
            row = [x for x in row if x > 0 and x not in hist]
            ranks.append(row.index(t) if t in row else 10 ** 6)
    return retrieval_metrics(np.array(ranks), ks)


def run(data, args):
    # Budget tuned for a 4-core CPU box: the method is intact (RQ-VAE semantic IDs + seq2seq +
    # constrained beam search, same d=128 / 4+4-layer architecture); only the training schedule is
    # trimmed (fewer epochs, fewer samples/epoch) so each dataset finishes in hours, not a full day,
    # and loses less to a container restart. Override via --set on the command line.
    cfg = dict(levels=3, codebook=256, rq_epochs=800, d=128, heads=4, ff=1024, n_enc=4, n_dec=4, dropout=0.1,
               max_items=20, n_user_tokens=2000, lr=1e-3, batch_size=256, max_epochs=20, samples_per_epoch=90000,
               eval_every=3, patience=3, beam=100, val_beam=20, text_dim=256, eval_cap=5000)
    cfg.update(args)
    t = Timer()
    emb = content_embeddings(data, cfg["text_dim"])
    sid = semantic_ids(emb, cfg["levels"], cfg["codebook"], cfg["rq_epochs"])
    log(f"semantic ids ready ({t():.0f}s): collisions max={sid[:, -1].max()}, shape={sid.shape}")
    td = TigerData(data, sid, cfg["n_user_tokens"], cfg["max_items"])
    trie = Trie(sid, td.level_sizes)
    model = TigerModel(td.level_sizes, cfg["n_user_tokens"], cfg["d"], cfg["heads"], cfg["ff"], cfg["n_enc"],
                       cfg["n_dec"], cfg["dropout"], cfg["max_items"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    # training samples: every prefix of every training sequence
    samp = [(u, t) for u in data.users for t in range(1, len(data.train_seq(u)))]
    samp = np.array(samp)
    rng = np.random.default_rng(0)
    val_users = rng.choice(data.users, min(2000, len(data.users)), replace=False)
    total_steps = cfg["max_epochs"] * (min(len(samp), cfg["samples_per_epoch"]) // cfg["batch_size"] + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=total_steps, pct_start=0.05)
    best, best_state, bad, start_ep = -1, None, 0, 1
    # Disk checkpoint keyed to the dataset: TIGER on CPU runs for hours and the container can be
    # recycled with no warning, so persist after every epoch and resume where we left off. The
    # semantic IDs / vocab are deterministic from the seed, so the rebuilt model loads cleanly.
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ckpt_dir = os.path.join(_root, "outputs", "ckpt"); os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"tiger_{data.name}.pt")
    sig = [cfg["max_epochs"], cfg["samples_per_epoch"], cfg["d"], cfg["n_enc"], cfg["n_dec"], list(td.level_sizes)]
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("sig") == sig:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            best, bad, best_state, start_ep = ck["best"], ck["bad"], ck["best_state"], ck["epoch"] + 1
            rng.bit_generator.state = ck["rng"]
            log(f"TIGER: resumed from checkpoint ep{ck['epoch']} (best NDCG@10={best:.4f}) -> continue ep{start_ep}")
        else:
            log("TIGER: checkpoint signature mismatch (config changed), starting fresh")
    log(f"TIGER: {len(samp)} training prefixes, vocab level sizes={td.level_sizes}")
    ep = start_ep - 1
    for ep in range(start_ep, cfg["max_epochs"] + 1):
        model.train()
        idx = rng.permutation(len(samp))[:cfg["samples_per_epoch"]]
        tot = 0.0
        for b in range(0, len(idx), cfg["batch_size"]):
            us, ts = samp[idx[b:b + cfg["batch_size"]]].T
            hists = [data.train_seq(u)[max(0, t - cfg["max_items"]):t] for u, t in zip(us, ts)]
            tgt_items = np.array([data.train_seq(u)[t] for u, t in zip(us, ts)])
            src = td.src(us, hists, model.user_base)
            tgt = torch.as_tensor(td.tokens[tgt_items])
            tin = torch.cat([torch.full((len(us), 1), model.BOS), tgt[:, :-1]], 1)
            logits = model.decode(tin, *model.encode(src))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), (tgt - model.code_base).reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(us)
        msg = f"[TIGER] ep{ep} loss={tot / len(idx):.4f} ({t():.0f}s)"
        stop = False
        if ep % cfg["eval_every"] == 0:
            v = evaluate_tiger(model, td, trie, data, "valid", cfg["val_beam"], users=val_users, ks=(10, 20))
            msg += f" valid NDCG@10={v['NDCG@10']:.4f} HR@10={v['HR@10']:.4f}"
            if v["NDCG@10"] > best:
                best, best_state, bad = v["NDCG@10"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    stop = True
        log(msg)
        torch.save({"sig": sig, "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "bad": bad, "best_state": best_state,
                    "rng": rng.bit_generator.state}, ckpt_path)
        if stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    cfg.update(epochs_run=ep, params=sum(p.numel() for p in model.parameters()), level_sizes=td.level_sizes,
               content_emb="tfidf+svd" if "text" in data.items.columns else "stats+categorical")
    # beam search is costly: cap the final evaluation user set (a mean over several thousand users is stable)
    eu = data.users
    if len(eu) > cfg["eval_cap"]:
        eu = np.random.default_rng(1).choice(eu, cfg["eval_cap"], replace=False)
        cfg["eval_users"] = int(len(eu))
    log(f"final evaluation with beam {cfg['beam']} on {len(eu)} users")
    valid_m = evaluate_tiger(model, td, trie, data, "valid", cfg["beam"], users=eu)
    test_m = evaluate_tiger(model, td, trie, data, "test", cfg["beam"], users=eu)
    if os.path.exists(ckpt_path):  # training finished: drop the resume checkpoint to free disk
        os.remove(ckpt_path)
    return valid_m, test_m, cfg
