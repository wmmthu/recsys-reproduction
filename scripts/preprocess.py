"""Preprocess raw datasets into a unified format.

Outputs (data/processed/<dataset>/):
  retrieval_items.parquet   item (1..N, 0=pad), raw_id, side features, text
  retrieval_seqs.parquet    user (1..M), item, ts   -- positive implicit feedback, time ordered
  rank_users.parquet        user, categorical user features            (ranking/rerank tracks)
  rank_items.parquet        item, categorical item features
  rank_events.parquet       user, item, ts, label, action, extra labels, ctx feats, split
  meta.json                 cardinalities / statistics

Usage: python scripts/preprocess.py [--datasets ml-1m kuairand beauty]
"""
import argparse
import ast
import gzip
import io
import json
import os
import tarfile
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")


def kcore(df, ucol, icol, k=5):
    """Iterative k-core filtering on a user-item interaction frame."""
    while True:
        ic = df[icol].value_counts()
        uc = df[ucol].value_counts()
        bad_i = ic[ic < k].index
        bad_u = uc[uc < k].index
        if len(bad_i) == 0 and len(bad_u) == 0:
            return df
        df = df[~df[icol].isin(bad_i) & ~df[ucol].isin(bad_u)]


def encode(series, min_count=1):
    """Map raw values to 1..K (0 reserved for pad / rare / missing)."""
    vc = series.value_counts()
    keep = vc[vc >= min_count].index
    mapping = {v: i + 1 for i, v in enumerate(sorted(keep, key=lambda x: str(x)))}
    return series.map(mapping).fillna(0).astype(np.int64), len(mapping) + 1


def make_retrieval(seq, item_feat=None, item_key="raw_id"):
    """seq: DataFrame[raw_user, raw_item, ts]; returns reindexed seqs and items."""
    seq = seq.sort_values(["raw_user", "ts"], kind="stable")
    seq = seq.drop_duplicates(["raw_user", "raw_item"], keep="first")
    seq = kcore(seq, "raw_user", "raw_item", 5)
    seq = seq.sort_values(["raw_user", "ts"], kind="stable")
    items = pd.DataFrame({"raw_id": sorted(seq.raw_item.unique(), key=str)})
    items["item"] = np.arange(1, len(items) + 1)
    users = pd.DataFrame({"raw_user": seq.raw_user.unique()})
    users["user"] = np.arange(1, len(users) + 1)
    seq = seq.merge(users, on="raw_user").merge(items.rename(columns={"raw_id": "raw_item"}), on="raw_item")
    seq = seq.sort_values(["user", "ts"], kind="stable")[["user", "item", "ts", "raw_user"]].reset_index(drop=True)
    if item_feat is not None:
        items = items.merge(item_feat, left_on="raw_id", right_on=item_key, how="left")
        if item_key != "raw_id":
            items = items.drop(columns=[item_key])
    return seq, items


def save(ds, **frames):
    d = os.path.join(OUT, ds)
    os.makedirs(d, exist_ok=True)
    meta = frames.pop("meta", {})
    for name, df in frames.items():
        df.to_parquet(os.path.join(d, f"{name}.parquet"), index=False, compression="zstd")
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[{ds}] saved:", {k: len(v) for k, v in frames.items()})
    print(json.dumps(meta, indent=1, ensure_ascii=False)[:1500])


# ----------------------------------------------------------------------------- ML-1M
def prep_ml1m():
    z = zipfile.ZipFile(os.path.join(RAW, "ml-1m", "ml-1m.zip"))
    rd = lambda n, cols: pd.read_csv(io.BytesIO(z.read(f"ml-1m/{n}")), sep="::", engine="python",
                                     names=cols, encoding="latin-1")
    ratings = rd("ratings.dat", ["raw_user", "raw_item", "rating", "ts"])
    users = rd("users.dat", ["raw_user", "gender", "age", "occupation", "zip"])
    movies = rd("movies.dat", ["raw_item", "title", "genres"])
    ratings["order"] = np.arange(len(ratings))  # stable tie-break as in the raw file

    # ---- item side info / text
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float).fillna(1990).astype(int)
    g = movies.genres.str.split("|")
    all_genres = sorted({x for l in g for x in l})
    gid = {x: i + 1 for i, x in enumerate(all_genres)}
    movies["genre1"] = g.map(lambda l: gid[l[0]])
    movies["genre2"] = g.map(lambda l: gid[l[1]] if len(l) > 1 else 0)
    movies["genre3"] = g.map(lambda l: gid[l[2]] if len(l) > 2 else 0)
    movies["year_bucket"] = np.clip((movies.year - 1915) // 5, 0, 20) + 1
    movies["text"] = movies.title + " | " + movies.genres.str.replace("|", " ")
    feat = movies[["raw_item", "genre1", "genre2", "genre3", "year_bucket", "text"]]

    # ---- retrieval track: all ratings as implicit feedback (SASRec / HSTU protocol)
    seq = ratings.sort_values(["raw_user", "ts", "order"], kind="stable")[["raw_user", "raw_item", "ts"]]
    rseq, ritems = make_retrieval(seq, feat, item_key="raw_item")

    # ---- ranking track
    u = users.copy()
    u["user"], _ = encode(u.raw_user)
    u["gender"], n_gender = encode(u.gender)
    u["age"], n_age = encode(u.age)
    u["occupation"], n_occ = encode(u.occupation)
    u["zip2"], n_zip = encode(u.zip.astype(str).str[:2], min_count=5)
    it = movies.copy()
    it["item"], n_item = encode(it.raw_item)
    ev = ratings.merge(u[["raw_user", "user"]], on="raw_user").merge(it[["raw_item", "item"]], on="raw_item")
    ev = ev.sort_values(["user", "ts", "order"], kind="stable").reset_index(drop=True)
    ev["label"] = (ev.rating >= 4).astype(np.int8)
    ev["action"] = ev.rating.astype(np.int64)  # 1..5 history action token
    dt = pd.to_datetime(ev.ts, unit="s")
    ev["hour"] = dt.dt.hour + 1
    ev["weekday"] = dt.dt.weekday + 1
    # per-user chronological split: last 10% test, previous 10% valid
    n = ev.groupby("user").user.transform("size")
    pos = ev.groupby("user").cumcount()
    n_hold = np.maximum(1, (n * 0.1).astype(int))
    ev["split"] = np.where(pos >= n - n_hold, 2, np.where(pos >= n - 2 * n_hold, 1, 0)).astype(np.int8)
    rank_events = ev[["user", "item", "ts", "label", "action", "rating", "hour", "weekday", "split"]]
    rank_users = u[["user", "raw_user", "gender", "age", "occupation", "zip2"]].sort_values("user")
    rank_items = it[["item", "genre1", "genre2", "genre3", "year_bucket"]].sort_values("item")
    meta = {
        "name": "ml-1m",
        "retrieval": {"users": int(rseq.user.nunique()), "items": int(len(ritems)), "interactions": int(len(rseq))},
        "ranking": {
            "users": int(rank_users.user.nunique()), "items": int(n_item - 1), "events": int(len(ev)),
            "pos_rate": float(ev.label.mean()), "split_sizes": ev.split.value_counts().sort_index().tolist(),
            "user_feats": {"gender": n_gender, "age": n_age, "occupation": n_occ, "zip2": n_zip},
            "item_feats": {"genre1": len(gid) + 1, "genre2": len(gid) + 1, "genre3": len(gid) + 1, "year_bucket": 22},
            "ctx_feats": {"hour": 25, "weekday": 8},
            "n_actions": 6, "label": "rating>=4", "extra_labels": [],
        },
    }
    save("ml-1m", retrieval_seqs=rseq, retrieval_items=ritems, rank_events=rank_events,
         rank_users=rank_users, rank_items=rank_items, meta=meta)


# ----------------------------------------------------------------------------- KuaiRand-Pure
def prep_kuairand():
    tf = tarfile.open(os.path.join(RAW, "kuairand-pure", "KuaiRand-Pure.tar.gz"))
    rd = lambda n: pd.read_csv(tf.extractfile(f"KuaiRand-Pure/data/{n}"))
    log = pd.concat([rd("log_standard_4_08_to_4_21_pure.csv"), rd("log_standard_4_22_to_5_08_pure.csv")])
    log["order"] = np.arange(len(log))
    log = log.sort_values(["user_id", "time_ms", "order"], kind="stable").reset_index(drop=True)
    users = rd("user_features_pure.csv")
    vb = rd("video_features_basic_pure.csv")
    vs = rd("video_features_statistic_pure.csv")

    # ---- item side features
    v = vb.merge(vs, on="video_id", how="left")
    v["tag1"] = v.tag.astype(str).str.split(",").str[0]
    v["dur_bucket"] = pd.cut(v.video_duration.fillna(-1) / 1000, [-2, 0, 7, 15, 30, 60, 120, 300, 1e9], labels=False)
    up = pd.to_datetime(v.upload_dt, errors="coerce")
    v["upload_age"] = pd.cut((pd.Timestamp("2022-04-08") - up).dt.days.fillna(9999),
                             [-1e9, 0, 7, 30, 90, 365, 1e9], labels=False)
    cat_item = ["author_id", "video_type", "upload_type", "visible_status", "music_type", "tag1", "dur_bucket", "upload_age"]
    item_cards = {}
    for c in cat_item:
        v[c], item_cards[c] = encode(v[c].astype(str), min_count=2 if c == "author_id" else 1)
    # dense content vector for TIGER semantic IDs (no text available): log-scaled statistics
    stat_cols = [c for c in vs.columns if c != "video_id"]
    for c in stat_cols:
        v[c] = np.log1p(v[c].fillna(0).clip(lower=0)).astype(np.float32)

    # ---- retrieval track: click sequences
    clicks = log[log.is_click == 1][["user_id", "video_id", "time_ms"]]
    clicks.columns = ["raw_user", "raw_item", "ts"]
    feat = v[["video_id"] + cat_item + stat_cols]
    rseq, ritems = make_retrieval(clicks, feat, item_key="video_id")

    # ---- ranking track: exposure log with click labels
    ucat = ["user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
            "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range"] + \
           [f"onehot_feat{i}" for i in range(18)]
    u = users.copy()
    user_cards = {}
    u["user"], n_user = encode(u.user_id)
    for c in ucat:
        u[c], user_cards[c] = encode(u[c].astype(str))
    v["item"], n_item = encode(v.video_id)
    ev = log.merge(u[["user_id", "user"]], on="user_id").merge(v[["video_id", "item"]], on="video_id")
    ev = ev.sort_values(["user", "time_ms", "order"], kind="stable").reset_index(drop=True)
    ev["ts"] = ev.time_ms
    ev["label"] = ev.is_click.astype(np.int8)
    deep = ((ev.long_view + ev.is_like + ev.is_follow + ev.is_comment + ev.is_forward) > 0) & (ev.is_click == 1)
    ev["action"] = (1 + ev.is_click + deep.astype(int)).astype(np.int64)  # 1 exposed, 2 click, 3 click+deep
    ev["hour"] = (ev.hourmin // 100).astype(int) + 1
    ev["weekday"] = pd.to_datetime(ev.date.astype(str)).dt.weekday + 1
    ev["tab"] = ev.tab.astype(int) + 1
    ev["split"] = np.select([ev.date <= 20220426, ev.date <= 20220501], [0, 1], 2).astype(np.int8)
    for c in ["long_view", "is_like", "is_follow", "is_comment", "is_forward"]:
        ev[c] = ev[c].astype(np.int8)
    rank_events = ev[["user", "item", "ts", "label", "action", "long_view", "is_like", "is_follow", "is_comment",
                      "is_forward", "hour", "weekday", "tab", "split"]]
    rank_users = u[["user"] + ucat].assign(raw_user=u.user_id).sort_values("user")
    rank_items = v[["item"] + cat_item].sort_values("item")
    meta = {
        "name": "kuairand-pure",
        "retrieval": {"users": int(rseq.user.nunique()), "items": int(len(ritems)), "interactions": int(len(rseq)),
                      "dense_content_cols": stat_cols},
        "ranking": {
            "users": int(n_user - 1), "items": int(n_item - 1), "events": int(len(ev)),
            "pos_rate": float(ev.label.mean()), "split_sizes": ev.split.value_counts().sort_index().tolist(),
            "split_rule": "train<=2022-04-26, valid 04-27..05-01, test 05-02..05-08",
            "user_feats": user_cards, "item_feats": item_cards,
            "ctx_feats": {"hour": 25, "weekday": 8, "tab": int(ev.tab.max()) + 1},
            "n_actions": 4, "label": "is_click",
            "extra_labels": ["long_view", "is_like", "is_follow", "is_comment", "is_forward"],
        },
    }
    save("kuairand", retrieval_seqs=rseq, retrieval_items=ritems, rank_events=rank_events,
         rank_users=rank_users, rank_items=rank_items, meta=meta)


# ----------------------------------------------------------------------------- Amazon Beauty
def read_meta_beauty(asins):
    """Read item metadata for the given asins. Prefers the filtered file committed to the repo."""
    small = os.path.join(RAW, "amazon-beauty", "meta_Beauty_5core.json.gz")
    full = os.path.join(RAW, "amazon-beauty", "meta_Beauty.json.gz")
    rows = []
    if os.path.exists(full):
        with gzip.open(full, "rt") as f, gzip.open(small, "wt") as out:
            for line in f:
                d = ast.literal_eval(line)
                if d["asin"] in asins:
                    rows.append(d)
                    out.write(json.dumps(d) + "\n")
    else:
        with gzip.open(small, "rt") as f:
            rows = [json.loads(l) for l in f]
    return pd.DataFrame(rows)


def prep_beauty():
    rows = []
    with gzip.open(os.path.join(RAW, "amazon-beauty", "reviews_Beauty_5.json.gz"), "rt") as f:
        for line in f:
            d = json.loads(line)
            rows.append((d["reviewerID"], d["asin"], d["unixReviewTime"], d["overall"]))
    rv = pd.DataFrame(rows, columns=["raw_user", "raw_item", "ts", "rating"])
    meta = read_meta_beauty(set(rv.raw_item))
    meta["brand"] = meta.get("brand", pd.Series(index=meta.index, dtype=object)).fillna("")
    meta["title"] = meta.title.fillna("")
    meta["cats"] = meta.categories.map(lambda c: " > ".join(c[0]) if isinstance(c, list) and c else "")
    meta["cat2"] = meta.categories.map(lambda c: c[0][1] if isinstance(c, list) and c and len(c[0]) > 1 else "")
    meta["cat3"] = meta.categories.map(lambda c: c[0][2] if isinstance(c, list) and c and len(c[0]) > 2 else "")
    meta["price"] = pd.to_numeric(meta.get("price"), errors="coerce")
    meta["price_bucket"] = pd.cut(meta.price.fillna(-1), [-2, 0, 5, 10, 20, 40, 80, 1e9], labels=False)
    desc = meta.get("description", pd.Series("", index=meta.index)).fillna("").astype(str).str[:300]
    meta["text"] = ("Title: " + meta.title + " | Brand: " + meta.brand + " | Categories: " + meta.cats +
                    " | Price: " + meta.price.map(lambda p: f"{p:.2f}" if p == p else "unknown") + " | " + desc)
    for c in ["brand", "cat2", "cat3"]:
        meta[c], _ = encode(meta[c].astype(str).replace("", np.nan).dropna().reindex(meta.index).fillna("__na__"))
    meta["price_bucket"] = meta.price_bucket.astype(int) + 1
    feat = meta[["asin", "brand", "cat2", "cat3", "price_bucket", "text"]]
    rseq, ritems = make_retrieval(rv[["raw_user", "raw_item", "ts"]], feat, item_key="asin")
    rseq["raw_user"] = rseq.raw_user.astype(str)
    ritems["text"] = ritems.text.fillna("")
    for c in ["brand", "cat2", "cat3", "price_bucket"]:
        ritems[c] = ritems[c].fillna(0).astype(np.int64)
    m = {"name": "amazon-beauty",
         "retrieval": {"users": int(rseq.user.nunique()), "items": int(len(ritems)), "interactions": int(len(rseq))}}
    save("beauty", retrieval_seqs=rseq, retrieval_items=ritems, meta=m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ml-1m", "kuairand", "beauty"])
    args = ap.parse_args()
    fns = {"ml-1m": prep_ml1m, "kuairand": prep_kuairand, "beauty": prep_beauty}
    for ds in args.datasets:
        fns[ds]()
