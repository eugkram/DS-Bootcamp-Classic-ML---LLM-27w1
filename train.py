import lightgbm as lgb
import features as F
import argparse

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "label_gain": [0, 1, 2, 3],
    "eval_at": [10],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "seed": 42,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}
def group_sizes(df):
    # строки одной выдачи идут подряд, поэтому groupby без сортировки даёт правильные размеры
    return df.groupby("search_id", sort=False).size().to_numpy()

def make_ds(df, ref=None):
    return lgb.Dataset(
        df[F.FEATS], df["target"].astype(int),
        group=group_sizes(df), reference=ref)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="папка с train.csv.gz и др.")
    parser.add_argument("--model", default="model.txt", help="куда сохранить модель")
    args = parser.parse_args()

    train, _, _ = F.load_raw(args.data_dir)
    train_f = (
        F.add_features(train)
        .sort_values("search_id", kind="stable")
        .reset_index(drop=True)
    )

    # 1. валидация по времени с ранней остановкой
    cutoff = train_f["day"].quantile(0.8)
    tr = train_f[train_f["day"] < cutoff].reset_index(drop=True)
    va = train_f[train_f["day"] >= cutoff].reset_index(drop=True)

    dtr = make_ds(tr)
    dva = make_ds(va, ref=dtr)
    m = lgb.train(
    PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
)

    best = m.best_iteration or m.current_iteration()
    va["score"] = m.predict(va[F.FEATS], num_iteration=best)
    print("лучшее число итераций:", best)
    print("валидация, модель:", round(F.ndcg_at_10(va, "score"), 6))
    print("валидация, pctr:  ", round(F.ndcg_at_10(va, "pctr"), 6))

# 2. финальное обучение на всём train с запасом итераций
    final_rounds = max(int(best * 1.1), best + 50)
    model = lgb.train(PARAMS, make_ds(train_f), num_boost_round=final_rounds)
    model.save_model(args.model)
    print("модель сохранена:", args.model)

if __name__ == "__main__":
    main()