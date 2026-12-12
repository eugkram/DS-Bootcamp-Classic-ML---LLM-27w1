import re
from pathlib import Path
import numpy as np
import pandas as pd

DISC = 1.0 / np.log2(np.arange(2, 12))  # позиции 1..10
ID = {"search_id": str, "item_id": str}

FEATS = [
    "pctr", "pctr_rank", "pctr_dev", "log_price", "price_rank",
    "item_age_days", "n_items", "category", "location_id", "day",
    "q_t_overlap", "q_t_jaccard", "title_missing", "title_hidden",
    "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "price_vs_user_logcat_median_7d",
    "logcat_share_rank", "logcat_share_dev", "user_logcat_median_view_price_7d",
]

def tokens(s):
    return set(re.findall(r"\w+", str(s).lower())) if pd.notna(s) else set()

def add_features(df):
    df = df.copy()
    g = df.groupby("search_id")
    # относительные признаки внутри выдачи
    df["pctr_rank"] = g["pctr"].rank(ascending=False, method="min")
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
    # доля просмотров логической категории: ранг и отклонение внутри выдачи
    share = df["user_logcat_view_share_7d"]
    df["logcat_share_rank"] = g["user_logcat_view_share_7d"].rank(ascending=False, method="min")
    df["logcat_share_dev"] = share - g["user_logcat_view_share_7d"].transform("mean")
    return df

def ndcg_at_10(df, score_col):
    total, n = 0.0, 0
    for _, g in df.groupby("search_id", sort=False):
        if g["target"].max() <= 0:
            continue
        g = g.sort_values([score_col, "item_id"], ascending=[False, True])
        t = g["target"].to_numpy(dtype=float)
        k = min(10, len(t))
        dcg = (t[:k] * DISC[:k]).sum()
        idcg = (np.sort(t)[::-1][:k] * DISC[:k]).sum()
        total += dcg / idcg
        n += 1
    return total / n

def load_raw(data_dir="."):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv.gz", dtype=ID)
    test = pd.read_csv(data_dir / "test.csv.gz", dtype=ID)
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype=ID)
    assert (
        set(map(tuple, sample[["search_id", "item_id"]].values))
        == set(map(tuple, test[["search_id", "item_id"]].values))
    ), "sample_submission и test различаются по набору (search_id, item_id)"
    return train, test, sample

def check_submission(sub, sample):
    assert len(sub) == len(sample), "число строк в submission не совпадает с sample"
    assert sub["score"].notna().all(), "есть пары без скора"
    assert np.isfinite(sub["score"]).all(), "есть inf/NaN в score"
    assert set(map(tuple, sub[["search_id", "item_id"]].values)) == set(
        map(tuple, sample[["search_id", "item_id"]].values)
    ), "набор пар в submission не совпадает с sample"