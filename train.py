import numpy as np
import pandas as pd
import lightgbm as lgb
import re

DISC = 1.0 / np.log2(np.arange(2, 12))  # позиции 1..10

def ndcg_at_10(df, score_col):
    total, n = 0.0, 0
    for _, g in df.groupby("search_id", sort=False):
        t = g["target"].to_numpy(dtype=float)
        if t.max() <= 0:
            continue
        s = g[score_col].to_numpy(dtype=float)
        ids = g["item_id"].to_numpy()
        order = np.lexsort((ids, -s))
        k = min(10, len(t))
        dcg = (t[order][:k] * DISC[:k]).sum()
        idcg = (np.sort(t)[::-1][:k] * DISC[:k]).sum()
        total += dcg / idcg
        n += 1
    return total / n


def tokens(s):
    return set(re.findall(r"\w+", str(s).lower())) if pd.notna(s) else set()



ID = {"search_id": str, "item_id": str}
train = pd.read_csv("train.csv.gz", dtype=ID)
test = pd.read_csv("test.csv.gz", dtype=ID)
sample = pd.read_csv("sample_submission.csv", dtype=ID)

def add_features(df):
    df = df.copy()
    g = df.groupby("search_id")

    # относительные признаки внутри выдачи
    df["pctr_rank"] = g["pctr"].rank(ascending=False, method="first")
    df["pctr_dev"] = df["pctr"] - g["pctr"].transform("mean")
    df["log_price"] = np.log1p(df["price"])
    df["price_rank"] = g["log_price"].rank(pct=True)
    df["n_items"] = g["item_id"].transform("size")

    # совпадение запроса и заголовка
    q = df["query"].map(tokens)
    t = df["title"].map(tokens)
    inter = np.array([len(a & b) for a, b in zip(q, t)])
    union = np.array([len(a | b) for a, b in zip(q, t)])
    df["q_t_overlap"] = inter
    df["q_t_jaccard"] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    df["title_missing"] = df["title"].isna().astype(int)
    df["title_hidden"] = df["title"].fillna("").str.contains(r"\[скрыто\]", regex=True).astype(int)

    return df

train_f = add_features(train).sort_values("search_id", kind="stable")
test_f = add_features(test)

FEATS = [
    "pctr", "pctr_rank", "pctr_dev", "log_price", "price_rank",
    "item_age_days", "n_items", "category", "location_id", "day",
    "q_t_overlap", "q_t_jaccard", "title_missing", "title_hidden",
    "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "price_vs_user_logcat_median_7d",
]

groups = train_f.groupby("search_id", sort=False).size().to_numpy()
params = {
    "objective": "lambdarank",
    "label_gain": list(range(32)),   # вес равен самому target: 0, 1, 3
    "eval_at": [10],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "seed": 42,
    "verbose": -1,
}
dtrain = lgb.Dataset(train_f[FEATS], train_f["target"].astype(int), group=groups)
model = lgb.train(params, dtrain, num_boost_round=300)
model.save_model("model.txt")

test_f["score"] = model.predict(test_f[FEATS])
sub = sample[["search_id", "item_id"]].merge(
    test_f[["search_id", "item_id", "score"]],
    on=["search_id", "item_id"], how="left",
)
sub.to_csv("submission.csv", index=False)
print("submission.csv создан, строк:", len(sub))

cutoff = train_f["day"].quantile(0.8)
tr = train_f[train_f["day"] < cutoff].sort_values("search_id", kind="stable")
va = train_f[train_f["day"] >= cutoff].copy()

g_tr = tr.groupby("search_id", sort=False).size().to_numpy()
m = lgb.train(params, lgb.Dataset(tr[FEATS], tr["target"].astype(int), group=g_tr),
              num_boost_round=300)
va["score"] = m.predict(va[FEATS])

print("валидация, модель:", round(ndcg_at_10(va, "score"), 6))
print("валидация, pctr:  ", round(ndcg_at_10(va, "pctr"), 6))

print(train[["user_views_7d", "user_logcat_view_share_7d"]].describe().round(3))
print(test[["user_views_7d", "user_logcat_view_share_7d"]].describe().round(3))