import argparse
import lightgbm as lgb
import features as F

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="папка с данными")
    parser.add_argument("--model", default="model.txt", help="файл модели из train.py")
    parser.add_argument("--out", default="submission.csv", help="куда записать ответ")
    args = parser.parse_args()

    _, test, sample = F.load_raw(args.data_dir)
    # те же признаки, что и при обучении: одна и та же функция
    test_f = F.add_features(test)

    model = lgb.Booster(model_file=args.model)
    test_f["score"] = model.predict(test_f[F.FEATS])

    sub = sample[["search_id", "item_id"]].merge(
        test_f[["search_id", "item_id", "score"]],
        on=["search_id", "item_id"], how="left",
    )
    F.check_submission(sub, sample)
    sub.to_csv(args.out, index=False)
    print(f"{args.out} создан, строк: {len(sub)}")


if __name__ == "__main__":
    main()