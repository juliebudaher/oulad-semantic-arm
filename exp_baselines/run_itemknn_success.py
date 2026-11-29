"""Fair comparison: item-kNN and popularity trained only on successful (Pass/Distinction)
train students, same splits as all other runs (seed 42, test 20%, min_item 5), site level,
cutoffs 30/60/90, K=10."""
import os, sys
from multiprocessing import Pool
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_baselines import PRESENTATIONS, CACHE, per_user_rows, SEED, TEST_FRAC, MIN_ITEM  # noqa
import oulad_pipeline as op  # noqa


def run(pres):
    df = op.load_oulad(os.path.join(CACHE, pres), [pres])
    out = []
    for c in [30, 60, 90]:
        sp = op.build_split(df, "site", c, test_frac=TEST_FRAC, outcome_filter="success",
                            min_item_students=MIN_ITEM, seed=SEED)
        out.append(per_user_rows(pres, c, 10, "item_knn_success", op.rec_itemknn(sp, 10), sp))
        out.append(per_user_rows(pres, c, 10, "popularity_success", op.rec_popularity(sp, 10), sp))
    return pd.concat(out)


if __name__ == "__main__":
    with Pool(2) as p:
        res = pd.concat(p.map(run, PRESENTATIONS))
    res.to_csv(os.path.join(HERE, "per_user_success_baselines.csv.gz"), index=False)
    print(res.groupby(["cutoff", "method"]).NDCG.mean().round(3))
