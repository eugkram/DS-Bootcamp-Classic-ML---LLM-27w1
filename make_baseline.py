import pandas as pd

ID = {"search_id": str, "item_id": str}
test = pd.read_csv("test.csv.gz", dtype=ID)
sample = pd.read_csv("sample_submission.csv", dtype=ID)

sub = sample[["search_id", "item_id"]].merge(
    test[["search_id", "item_id", "pctr"]],
    on=["search_id", "item_id"], how="left",
)
sub["score"] = sub["pctr"]
sub[["search_id", "item_id", "score"]].to_csv("submission.csv", index=False)
print("submission.csv создан, строк:", len(sub))