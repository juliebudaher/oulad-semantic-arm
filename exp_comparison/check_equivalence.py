"""Checks: (1) mine_pairs(lift 0) == mlxtend apriori+association_rules (run_baselines.mine_rules_fast) at
lift 0 on 3 presentations; (2) framework per-user metrics == exp_semantic/per_user_tuned.parquet;
(3) baselines recomputed here == exp_baselines per-user files (cutoff 60, K 10)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "./exp_baselines")
from run_baselines import mine_rules_fast  # noqa
sys.path.insert(1, "./exp_semantic")
import oulad_pipeline as op, semrec  # noqa

out = []
for p in ["AAA_2013J", "DDD_2013J", "GGG_2014J"]:
    df = op.load_oulad(f"./exp_baselines/cache/{p}", [p])
    sp = op.build_split(df, "site", 60, outcome_filter="success", seed=42)
    a, _, _ = mine_rules_fast(sp, 0.05, 0.7, 0.0, 2)
    b = semrec.mine_pairs(sp.train, 0.05, 0.7, 0.0)
    A = {(next(iter(x)), next(iter(y))): (round(c, 9), round(l, 9)) for x, y, c, l in zip(a.antecedents, a.consequents, a.confidence, a.lift)}
    B = {(x, y): (round(c, 9), round(l, 9)) for x, y, c, l in zip(b.antecedent, b.consequent, b.confidence, b.lift)}
    out.append(f"{p}: mlxtend={len(A)} mine_pairs={len(B)} identical={A == B}")

R = pd.read_csv("./exp_comparison/per_user_comparison.csv.gz")
T = pd.read_parquet("./exp_semantic/per_user_tuned.parquet")
T = T[T.method == "sem_tuned[succ_nolift]"]
m = R[R.method == "framework_selected"].merge(T, on=["presentation", "cutoff", "K", "sid"], suffixes=("", "_old"))
out.append(f"framework vs per_user_tuned: rows {len(m)} / {len(T)}; max |dNDCG| {np.abs(m.NDCG - m.NDCG_old).max():.2e}; max |dP| {np.abs(m.P - m.P_old).max():.2e}")

B1 = pd.read_csv("./exp_baselines/per_user.csv.gz")
B1 = B1[(B1.level == "site") & (B1.cutoff == 60) & (B1.K == 10)]
B2 = pd.read_csv("./exp_baselines/per_user_success_baselines.csv.gz")
B2 = B2[(B2.cutoff == 60) & (B2.K == 10)]
for new, old, src in [("popularity_all", "popularity", B1), ("item_knn_all", "item_knn", B1), ("plain_arm_all", "plain_arm_all", B1),
                      ("popularity_success", "popularity_success", B2), ("item_knn_success", "item_knn_success", B2)]:
    x = R[(R.method == new) & (R.cutoff == 60) & (R.K == 10)].merge(src[src.method == old], on=["presentation", "sid"], suffixes=("", "_old"))
    out.append(f"{new} vs baseline {old}: rows {len(x)}; max |dNDCG| {np.abs(x.NDCG - x.NDCG_old).max():.2e}")
open("./exp_comparison/checks.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
