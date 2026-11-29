"""Statistical summaries of the robustness checks, from the outputs of the other experiments.
   fallback_tests.csv       framework vs each method in the cutoff-limited setting (Table 9)
   chrono_table_c60.csv     chronological vs within-presentation NDCG@10 for both alignments (Table 8)
   module_level_c60_k10.csv framework vs each method over the means of the 7 modules (Section 9.1)
Run from the root of the repository after run_fallback_filter.py, exp_chrono/ and exp_comparison/."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

D = "./exp_robustness"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out


# ---- fallback tests (cutoff-limited setting)
S = pd.read_csv(f"{D}/fallback_filter_per_presentation.csv")
A = S[S.setting == "A_cutoff_limited"]
rows = []
for d in (30, 60, 90):
    p = A[A.cutoff == d].pivot(index="presentation", columns="method", values="NDCG")
    for m in ["plain_arm", "arm_popfill", "arm_typefill", "popularity", "item_knn"]:
        diff = p.framework - p[m]
        rng = np.random.default_rng(0)
        bs = [rng.choice(diff.values, len(diff)).mean() for _ in range(10000)]
        rows.append(dict(cutoff=d, vs=m, mean_diff=diff.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         fw_better=int((diff > 0).sum()), worse=int((diff < 0).sum()), p=wilcoxon(p.framework, p[m]).pvalue))
R = pd.DataFrame(rows)
R["p_holm"] = R.groupby("cutoff").p.transform(lambda s: holm(s.values))
R.to_csv(f"{D}/fallback_tests.csv", index=False)

# ---- Table 8: retrospective and cutoff-safe alignments, cutoff 60, 18 pairs
C = pd.read_csv("./exp_chrono/step2_chrono_per_pair.csv")
C = C[(C.cutoff == 60) & (C.eval_students == "paper_test_students")]
W = pd.read_csv("./exp_chrono/step2_within_reference_per_pair.csv"); W = W[W.cutoff == 60]
J = C.merge(W, on=["module", "train", "test", "kind", "cutoff", "method"], suffixes=("_c", "_w"))
retro = J.groupby("method")[["NDCG_c", "NDCG_w"]].mean()
retro["p"] = pd.Series({m: wilcoxon(g.NDCG_c, g.NDCG_w).pvalue for m, g in J.groupby("method")})
Rs = pd.read_csv("./exp_chrono/chrono_safe_per_pair.csv")
Rs = Rs[(Rs.cutoff == 60) & (Rs.eval_students == "paper_test_students")]
P = Rs.pivot_table(index=["module", "train", "test", "method"], columns="protocol", values="NDCG").reset_index()
safe = P.groupby("method")[["chronological", "within"]].mean()
safe["p"] = pd.Series({m: wilcoxon(g.chronological, g.within).pvalue for m, g in P.groupby("method")})
safe["pairs_worse"] = pd.Series({m: int((g.chronological < g.within).sum()) for m, g in P.groupby("method")})
retro.join(safe, lsuffix="_r").to_csv(f"{D}/chrono_table_c60.csv")

# ---- module-level tests, cutoff 60, K 10
U = pd.read_csv("./results/per_user_comparison.csv.gz")
U = U[(U.cutoff == 60) & (U.K == 10)]
pm = U.groupby(["method", "presentation"]).NDCG.mean().reset_index()
pm["module"] = pm.presentation.str[:3]
mm = pm.groupby(["method", "module"]).NDCG.mean().unstack(0)
FW = "framework_selected"
rows = []
for m in ["popularity_all", "item_knn_all", "plain_arm_all", "popularity_success", "item_knn_success", "fair_arm_success_nolift"]:
    d = mm[FW] - mm[m]
    rows.append(dict(method=m, mean_diff=round(d.mean(), 4), fw_better=int((d > 1e-12).sum()), fw_worse=int((d < -1e-12).sum()),
                     p=wilcoxon(mm[FW], mm[m]).pvalue))
pd.DataFrame(rows).to_csv(f"{D}/module_level_c60_k10.csv", index=False)
print("written: fallback_tests.csv, chrono_table_c60.csv, module_level_c60_k10.csv")
