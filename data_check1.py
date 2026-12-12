"""Проверка выбранных параметров на второй временной границе."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import features as F
from train import PARAMS, make_ds

CANDIDATES = {
    "текущие (63, 100)": {**PARAMS, "num_leaves": 63, "min_data_in_leaf": 100},
    "выбранные (15, 300)": {**PARAMS, "num_leaves": 15, "min_data_in_leaf": 300},
}
QUANTILES = [0.8, 0.7]

train, _, _ = F.load_raw(".")
train_f = (
    F.add_features(train)
    .sort_values("search_id", kind="stable")
    .reset_index(drop=True)
)

# делим по уникальным дням, а не по квантилю строк
days = np.sort(train_f["day"].unique())
print("уникальных дней:", len(days))

def split(q):
    cutoff = days[int(len(days) * q)]
    tr = train_f[train_f["day"] < cutoff].reset_index(drop=True)
    va = train_f[train_f["day"] >= cutoff].reset_index(drop=True)
    return tr, va

results = []
for q in QUANTILES:
    tr, va = split(q)
    print(
        f"q={q}: дней в va={va['day'].nunique()}, "
        f"строк tr={len(tr)}, va={len(va)}"
    )
    dtr = make_ds(tr)
    dva = make_ds(va, ref=dtr)
    for name, p in CANDIDATES.items():
        m = lgb.train(
            p, dtr, num_boost_round=2000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
        )
        va["score"] = m.predict(va[F.FEATS], num_iteration=m.best_iteration)
        ndcg = F.ndcg_at_10(va, "score")
        pctr = F.ndcg_at_10(va, "pctr")
        results.append({
            "quantile": q, "params": name, "best_iter": m.best_iteration,
            "ndcg_model": round(ndcg, 6), "ndcg_pctr": round(pctr, 6),
        })
        print(q, name, m.best_iteration, round(ndcg, 6), round(pctr, 6))

print()
print(pd.DataFrame(results).to_string(index=False))