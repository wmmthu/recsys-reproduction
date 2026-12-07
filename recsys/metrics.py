import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss


# ---------------------------------------------------------------- retrieval (leave-one-out, full ranking)
def rank_of_target(scores, targets):
    """scores [B, N] (masked entries = -inf), targets [B] -> pessimistic 0-based rank of target."""
    t = scores.gather(1, targets.view(-1, 1))
    greater = (scores > t).sum(1)
    equal = (scores == t).sum(1) - 1
    return (greater + equal).cpu().numpy()


def retrieval_metrics(ranks, ks=(5, 10, 20, 50, 200)):
    ranks = np.asarray(ranks)
    out = {}
    for k in ks:
        hit = ranks < k
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float(np.where(hit, 1.0 / np.log2(ranks + 2), 0.0).mean())
    out["MRR"] = float((1.0 / (ranks + 1)).mean())
    return out


# ---------------------------------------------------------------- ranking (CTR)
def gauc(users, labels, preds):
    """Impression-weighted user AUC over users that have both classes."""
    order = np.argsort(users, kind="stable")
    u, y, p = users[order], labels[order], preds[order]
    bounds = np.flatnonzero(np.diff(u)) + 1
    tot, wsum = 0.0, 0.0
    for yy, pp in zip(np.split(y, bounds), np.split(p, bounds)):
        if 0 < yy.sum() < len(yy):
            tot += roc_auc_score(yy, pp) * len(yy)
            wsum += len(yy)
    return tot / max(wsum, 1)


def ctr_metrics(users, labels, preds):
    preds = np.clip(preds, 1e-7, 1 - 1e-7)
    return {"AUC": float(roc_auc_score(labels, preds)), "GAUC": float(gauc(users, labels, preds)),
            "LogLoss": float(log_loss(labels, preds))}


# ---------------------------------------------------------------- re-ranking (list-wise)
def dcg(rels, k):
    rels = np.asarray(rels, dtype=float)[:k]
    return float((rels / np.log2(np.arange(2, len(rels) + 2))).sum())


def rerank_metrics(perms, labels, tags=None, ks=(3, 5, 10), extra_labels=None):
    """perms: [n_lists, T] chosen item indices (into each list, ordered); labels: [n_lists, N] binary.
    tags: [n_lists, N] item category ids for diversity. extra_labels: dict name -> [n_lists, N]."""
    perms = np.asarray(perms)
    labels = np.asarray(labels)
    out = {}
    for k in ks:
        if k > perms.shape[1]:
            continue
        nd, clicks = [], []
        for p, y in zip(perms, labels):
            ideal = dcg(np.sort(y)[::-1], k)
            nd.append(dcg(y[p], k) / ideal if ideal > 0 else 0.0)
            clicks.append(y[p[:k]].sum())
        out[f"NDCG@{k}"] = float(np.mean(nd))
        out[f"Click@{k}"] = float(np.mean(clicks))
    # MAP over the full permutation
    aps = []
    for p, y in zip(perms, labels):
        r = y[p]
        if r.sum() == 0:
            continue
        prec = np.cumsum(r) / np.arange(1, len(r) + 1)
        aps.append(float((prec * r).sum() / r.sum()))
    out["MAP"] = float(np.mean(aps)) if aps else 0.0
    if extra_labels:
        for name, lab in extra_labels.items():
            out[f"{name}@5"] = float(np.mean([np.asarray(l)[p[:5]].sum() for p, l in zip(perms, lab)]))
    if tags is not None:
        tags = np.asarray(tags)
        out["Diversity@5"] = float(np.mean([len(set(t[p[:5]].tolist())) for p, t in zip(perms, tags)]))
    return out
