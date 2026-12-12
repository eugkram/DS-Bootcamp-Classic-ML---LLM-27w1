"""Эксперименты с параметрами."""
import lightgbm as lgb
import pandas as pd
import features as F
from train import PARAMS, group_sizes, make_ds

train = pd.read_csv("train.csv.gz", usecols=["day"])
test = pd.read_csv("test.csv.gz", usecols=["day"])
print("train:", sorted(train["day"].unique()))
print("test: ", sorted(test["day"].unique()))
print(test["day"].value_counts().sort_index())

train, _, _ = F.load_raw(".")
train_f = (
    F.add_features(train)
    .sort_values("search_id", kind="stable")
    .reset_index(drop=True)
)

cutoff = train_f["day"].quantile(0.8)
tr = train_f[train_f["day"] < cutoff].reset_index(drop=True)
va = train_f[train_f["day"] >= cutoff].reset_index(drop=True)
dtr = make_ds(tr)
dva = make_ds(va, ref=dtr)

# 1. перебор num_leaves и min_data_in_leaf
for leaves, min_leaf in [(63, 100), (31, 100), (31, 300), (15, 300)]:
    p = {**PARAMS, "num_leaves": leaves, "min_data_in_leaf": min_leaf}
    m = lgb.train(
        p, dtr, num_boost_round=2000, valid_sets=[dva],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
    )
    va["score"] = m.predict(va[F.FEATS], num_iteration=m.best_iteration)
    print(leaves, min_leaf, m.best_iteration, round(F.ndcg_at_10(va, "score"), 6))

# 2. важность признаков — на модели с текущими параметрами
m = lgb.train(
    PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
)
importance = pd.Series(
    m.feature_importance(importance_type="gain"),
    index=F.FEATS,
).sort_values(ascending=False)
print(importance.round(1))