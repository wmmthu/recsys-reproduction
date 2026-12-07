"""Non-parametric retrieval: Pop, RecentPop (time-decayed), ItemCF, Swing."""
import numpy as np
import scipy.sparse as sp
import torch

from recsys.retrieval.data import evaluate
from recsys.utils import log, Timer


def _tiebreak(pop):
    p = torch.as_tensor(pop, dtype=torch.float32)
    return 1e-6 * p / p.max()


# ----------------------------------------------------------------------------- popularity
def run_pop(data, args):
    pop = data.item_popularity()
    s = torch.as_tensor(pop, dtype=torch.float32)
    fn = lambda users, seqs, tss, tgt_ts: s.expand(len(users), -1)
    return evaluate(fn, data, "valid"), evaluate(fn, data, "test"), {}


def run_recent_pop(data, args):
    """Time-decayed popularity: weight exp(-(T - t) / tau) with T = last training timestamp; tau tuned on valid."""
    items = np.concatenate([data.train_seq(u) for u in data.users])
    ts = np.concatenate([data.train_ts(u) for u in data.users]).astype(np.float64)
    T = ts.max()
    best = None
    for tau_days in [1, 7, 30, 90, 365]:
        w = np.exp(-(T - ts) / (tau_days * 86400.0))
        pop = np.bincount(items, weights=w, minlength=data.n_items + 1)
        s = torch.as_tensor(pop, dtype=torch.float32) + _tiebreak(data.item_popularity())
        fn = lambda users, seqs, tss, tgt_ts, s=s: s.expand(len(users), -1)
        v = evaluate(fn, data, "valid")
        log(f"RecentPop tau={tau_days}d valid NDCG@10={v['NDCG@10']:.4f} HR@50={v['HR@50']:.4f}")
        if best is None or v["HR@50"] > best[0]["HR@50"]:
            best = (v, fn, tau_days)
    v, fn, tau = best
    return v, evaluate(fn, data, "test"), {"tau_days": tau}


# ----------------------------------------------------------------------------- item-to-item
def _interaction_matrix(data):
    rows, cols = [], []
    for u in data.users:
        s = data.train_seq(u)
        rows.append(np.full(len(s), u))
        cols.append(s)
    R = sp.csr_matrix((np.ones(sum(map(len, cols)), np.float32), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(data.n_users + 1, data.n_items + 1))
    R.data[:] = 1.0
    return R


def _topk_sparse(S, k):
    """Keep the top-k entries of each row of a dense/sparse similarity matrix -> csr."""
    S = S.tocsr() if sp.issparse(S) else sp.csr_matrix(S)
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        st, en = S.indptr[i], S.indptr[i + 1]
        if en == st:
            continue
        idx, v = S.indices[st:en], S.data[st:en]
        if len(v) > k:
            top = np.argpartition(-v, k)[:k]
            idx, v = idx[top], v[top]
        rows.append(np.full(len(idx), i)); cols.append(idx); vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=S.shape)


def itemcf_sim(data, topk=200):
    R = _interaction_matrix(data)
    n_u = np.asarray(R.sum(1)).ravel()
    w = 1.0 / np.log1p(np.maximum(n_u, 1))  # IUF: active users contribute less
    C = (R.T @ sp.diags(w.astype(np.float32)) @ R).tocsr()
    C.setdiag(0); C.eliminate_zeros()
    n_i = np.asarray(R.sum(0)).ravel()
    inv = 1.0 / np.sqrt(np.maximum(n_i, 1))
    S = sp.diags(inv) @ C @ sp.diags(inv)
    return _topk_sparse(S, topk)


def swing_sim(data, alpha=1.0, max_users=300, topk=200, seed=0):
    """Swing (Yang et al. 2020): sim(i,j)=sum_{u,v in U_i&U_j} w_u w_v / (alpha + |I_u & I_v|), w_u = |I_u|^-0.5."""
    rng = np.random.default_rng(seed)
    R = _interaction_matrix(data)
    Rc = R.tocsc()
    n_u = np.asarray(R.sum(1)).ravel()
    wu = 1.0 / np.sqrt(np.maximum(n_u, 1))
    rows, cols, vals = [], [], []
    t = Timer()
    for i in range(1, data.n_items + 1):
        us = Rc.indices[Rc.indptr[i]:Rc.indptr[i + 1]]
        if len(us) < 2:
            continue
        if len(us) > max_users:
            us = rng.choice(us, max_users, replace=False)
        Ri = R[us]
        cidx = np.unique(Ri.indices)
        Rd = torch.as_tensor(Ri[:, cidx].toarray())
        overlap = Rd @ Rd.T
        w = torch.as_tensor(wu[us], dtype=torch.float32)
        W = (w[:, None] * w[None, :]) / (alpha + overlap)
        W.fill_diagonal_(0)
        s = ((W @ Rd) * Rd).sum(0).numpy()
        s[cidx == i] = 0
        nz = s > 0
        c, v = cidx[nz], s[nz]
        if len(v) > topk:
            top = np.argpartition(-v, topk)[:topk]
            c, v = c[top], v[top]
        rows.append(np.full(len(c), i)); cols.append(c); vals.append(v)
        if i % 2000 == 0:
            log(f"swing {i}/{data.n_items} items, {t():.0f}s")
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(data.n_items + 1, data.n_items + 1))


def i2i_scorer(S, data, last_n=50, decay=0.9):
    """score(u, j) = sum_k decay^k * S[h_{-k}, j] over the user's last `last_n` items (k=0 most recent)."""
    St = S.T.tocsr()
    tb = _tiebreak(data.item_popularity())

    def fn(users, seqs, tss, tgt_ts):
        rows, cols, vals = [], [], []
        for b, s in enumerate(seqs):
            h = s[-last_n:][::-1]
            rows.append(np.full(len(h), b)); cols.append(h); vals.append(decay ** np.arange(len(h)))
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(seqs), data.n_items + 1))
        sc = (St @ H.T).T.toarray()
        return torch.as_tensor(sc, dtype=torch.float32) + tb
    return fn


def _run_i2i(data, S, name):
    best = None
    for last_n, decay in [(50, 1.0), (50, 0.9), (50, 0.7), (50, 0.5), (50, 0.3), (200, 0.95)]:
        v = evaluate(i2i_scorer(S, data, last_n, decay), data, "valid")
        log(f"{name} last_n={last_n} decay={decay}: valid NDCG@10={v['NDCG@10']:.4f} HR@50={v['HR@50']:.4f}")
        if best is None or v["NDCG@10"] > best[0]["NDCG@10"]:
            best = (v, last_n, decay)
    v, last_n, decay = best
    return v, evaluate(i2i_scorer(S, data, last_n, decay), data, "test"), {"last_n": last_n, "decay": decay}


def run_itemcf(data, args):
    t = Timer()
    S = itemcf_sim(data, topk=args.get("topk", 200))
    log(f"ItemCF similarity built in {t():.1f}s, nnz={S.nnz}")
    v, te, cfg = _run_i2i(data, S, "ItemCF")
    cfg.update(topk=args.get("topk", 200), sim="cosine+IUF")
    return v, te, cfg


def run_swing(data, args):
    best = None
    for alpha in args.get("alphas", [1.0, 10.0]):
        t = Timer()
        S = swing_sim(data, alpha=alpha, max_users=args.get("max_users", 300), topk=args.get("topk", 200))
        log(f"Swing alpha={alpha} built in {t():.1f}s, nnz={S.nnz}")
        v, te, cfg = _run_i2i(data, S, f"Swing(a={alpha})")
        if best is None or v["NDCG@10"] > best[0]["NDCG@10"]:
            best = (v, te, dict(cfg, alpha=alpha, max_users=args.get("max_users", 300)))
    return best
