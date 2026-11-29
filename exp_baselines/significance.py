"""Paired significance tests from per_user.csv.gz.

1. Per presentation (site level, cutoff 60, K=10, NDCG): Wilcoxon signed-rank of
   each method vs plain_arm_all over the same test students (zero_method='wilcox',
   two-sided; p=1 when all differences are zero). Holm correction across the 22
   presentations within each comparison is added.
2. Across presentations: mean NDCG per presentation; Friedman test over the 4
   main methods (22 blocks) and Wilcoxon over the 22 presentation means of each
   method vs plain_arm_all.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REF = "plain_arm_all"
MAIN = ["popularity", "item_knn", "plain_arm_all", "plain_arm_success"]


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (n - r) * p[i])); adj[i] = run
    return adj


pu = pd.read_csv(f"{HERE}/per_user.csv.gz")
pu = pu[(pu.level == "site") & (pu.cutoff == 60) & (pu.K == 10)]
rows = []
for pres, g in pu.groupby("presentation"):
    w = g.pivot(index="sid", columns="method", values="NDCG")
    for m in w.columns:
        if m == REF:
            continue
        d = w[[m, REF]].dropna()
        diff = d[m] - d[REF]
        p = wilcoxon(d[m], d[REF]).pvalue if (diff != 0).any() else 1.0
        rows.append(dict(test="wilcoxon_per_user", presentation=pres, cutoff=60, K=10, metric="NDCG",
                         method=m, vs=REF, n=len(d), mean_method=d[m].mean(), mean_ref=d[REF].mean(),
                         mean_diff=diff.mean(), wins=(diff > 0).sum(), losses=(diff < 0).sum(),
                         ties=(diff == 0).sum(), statistic=np.nan, p_value=p))
sig = pd.DataFrame(rows)
sig["p_holm_across_pres"] = sig.groupby("method").p_value.transform(holm)

# Across presentations
means = pu.groupby(["presentation", "method"]).NDCG.mean().unstack()
across = []
m4 = means[MAIN].dropna()
st, p = friedmanchisquare(*[m4[c] for c in MAIN])
ranks = m4.rank(axis=1, ascending=False).mean()
across.append(dict(test="friedman_presentation_means", presentation="ALL(22)", cutoff=60, K=10,
                   metric="NDCG", method=";".join(MAIN), vs="",
                   n=len(m4), statistic=st, p_value=p,
                   note="mean ranks (1=best): " + ", ".join(f"{c}={ranks[c]:.2f}" for c in MAIN)))
for m in means.columns:
    if m == REF:
        continue
    d = means[[m, REF]].dropna()
    diff = d[m] - d[REF]
    r = wilcoxon(d[m], d[REF])
    across.append(dict(test="wilcoxon_presentation_means", presentation=f"ALL({len(d)})", cutoff=60, K=10,
                       metric="NDCG", method=m, vs=REF, n=len(d), mean_method=d[m].mean(),
                       mean_ref=d[REF].mean(), mean_diff=diff.mean(), wins=(diff > 0).sum(),
                       losses=(diff < 0).sum(), ties=(diff == 0).sum(), statistic=r.statistic,
                       p_value=r.pvalue))
out = pd.concat([sig, pd.DataFrame(across)], ignore_index=True)
out.to_csv(f"{HERE}/significance.csv", index=False)
print(out[out.test != "wilcoxon_per_user"].round(4).to_string())
print(sig.assign(sig05=sig.p_holm_across_pres < 0.05).groupby("method")
      .agg(n_pres=("presentation", "size"), method_better=("mean_diff", lambda x: (x > 0).sum()),
           sig_holm=("sig05", "sum")).to_string())
