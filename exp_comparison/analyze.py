"""Summary tables and statistics from the run_comparison.py outputs."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = "./exp_comparison"
R = pd.read_csv(f"{D}/per_user_comparison.csv.gz")
PR = pd.read_csv(f"{D}/pairs_framework_vs_fair.csv.gz")
CAT = pd.read_csv(f"{D}/catalog_coverage_all.csv")
MET = ["NDCG", "P", "R", "Hit", "has_rec"]
FW, FAIR = "framework_selected", "fair_arm_success_nolift"


def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if not np.any(np.abs(d) > 1e-12) else wilcoxon(a, b).pvalue


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


pm = R.groupby(["cutoff", "K", "method", "presentation"])[MET].mean().reset_index()
pm = pm.merge(CAT, on=["presentation", "cutoff", "K", "method"], how="left")

# ---------------- Framework vs plain ARM under the same conditions ----------------
rows = []
for (c, k), g in pm[pm.method.isin([FW, FAIR])].groupby(["cutoff", "K"]):
    a = g[g.method == FW].set_index("presentation").sort_index(); b = g[g.method == FAIR].set_index("presentation").sort_index()
    pr = PR[(PR.cutoff == c) & (PR.K == k)]
    u = R[(R.cutoff == c) & (R.K == k)].pivot_table(index=["presentation", "sid"], columns="method", values="NDCG")
    row = dict(cutoff=c, K=k)
    for m in ["NDCG", "P", "R", "Hit", "has_rec", "catalog_coverage"]:
        row[f"{m}_framework"] = a[m].mean(); row[f"{m}_fair"] = b[m].mean()
    dn = a.NDCG - b.NDCG
    row.update(NDCG_diff=dn.mean(), pres_wins=int((dn > 1e-12).sum()), pres_losses=int((dn < -1e-12).sum()),
               pres_ties=int((dn.abs() <= 1e-12).sum()), p_wilcoxon_pres_NDCG=wil(a.NDCG, b.NDCG),
               p_wilcoxon_pres_P=wil(a.P, b.P), p_wilcoxon_pres_R=wil(a.R, b.R), p_wilcoxon_pres_Hit=wil(a.Hit, b.Hit),
               p_wilcoxon_users_NDCG=wil(u[FW], u[FAIR]), n_users=len(u),
               user_NDCG_better=int((u[FW] - u[FAIR] > 1e-12).sum()), user_NDCG_worse=int((u[FW] - u[FAIR] < -1e-12).sum()),
               pct_identical_list=100 * pr.identical_list.mean(), pct_identical_set=100 * pr.identical_set.mean(),
               mean_overlap=pr.overlap.mean())
    rows.append(row)
t1 = pd.DataFrame(rows); t1.to_csv(f"{D}/task1_framework_vs_fair_arm.csv", index=False)
pp = pm[pm.method.isin([FW, FAIR]) & (pm.cutoff == 60) & (pm.K == 10)].pivot(index="presentation", columns="method", values=["NDCG", "has_rec"])
pp.columns = [f"{a}_{b}" for a, b in pp.columns]
pr60 = PR[(PR.cutoff == 60) & (PR.K == 10)].groupby("presentation").agg(pct_identical_list=("identical_list", "mean"), mean_overlap=("overlap", "mean"))
pp.join(pr60).to_csv(f"{D}/task1_per_presentation_c60_k10.csv")

# ---------------- Ablation of the selected setting ----------------
ab = ["framework_selected", "abl_no_hierarchy", "abl_no_pruning", "abl_no_ranking", "abl_no_closure", FAIR]
g = pm[(pm.cutoff == 60) & (pm.K == 10) & pm.method.isin(ab)]
full = g[g.method == FW].set_index("presentation").sort_index()
rows = []
for m in ab:
    x = g[g.method == m].set_index("presentation").sort_index()
    rows.append(dict(method=m, **{k: x[k].mean() for k in MET + ["catalog_coverage"]}, NDCG_diff_vs_full=(x.NDCG - full.NDCG).mean(),
                     pres_better=int((x.NDCG - full.NDCG > 1e-12).sum()), pres_worse=int((x.NDCG - full.NDCG < -1e-12).sum()),
                     p_wilcoxon_vs_full=wil(x.NDCG, full.NDCG)))
pd.DataFrame(rows).to_csv(f"{D}/task2_ablation_c60_k10.csv", index=False)

# diagnostics (a), (b)
p6 = PR[(PR.cutoff == 60) & (PR.K == 10)]
diag = dict(share_slots_generalised=p6.n_gen_slots.sum() / p6.len_sem.sum(),
            share_slots_gen_antecedent=(p6.n_gen_slots - p6.n_class_slots).sum() / p6.len_sem.sum(),
            share_slots_class_consequent=p6.n_class_slots.sum() / p6.len_sem.sum(),
            share_students_any_generalised=(p6.n_gen_slots > 0).mean(),
            share_students_any_class_slot=(p6.n_class_slots > 0).mean(),
            mean_presentation_share_slots_generalised=p6.groupby("presentation").apply(lambda q: q.n_gen_slots.sum() / q.len_sem.sum()).mean(),
            n_students=len(p6))
for kk in [5, 10]:
    q = PR[(PR.cutoff == 60) & (PR.K == kk)]
    diag[f"K{kk}_share_slots_generalised"] = q.n_gen_slots.sum() / q.len_sem.sum()
    diag[f"K{kk}_share_students_any_generalised"] = (q.n_gen_slots > 0).mean()
pd.Series(diag).to_csv(f"{D}/task2_generalised_share_c60.csv", header=["value"])

u = R[(R.cutoff == 60) & (R.K == 10)].merge(p6[["presentation", "sid", "n_spec_candidates", "len_fair"]], on=["presentation", "sid"])
groups = {"all": u.n_input >= 0, "cold_start_le5_inputs": u.n_input <= 5,
          "spec_candidates_lt_K": u.n_spec_candidates < 10, "fair_arm_list_lt_K": u.len_fair < 10}
rows = []
for gname, mask in groups.items():
    for m in [FW, FAIR, "abl_no_hierarchy", "popularity_success", "item_knn_success"]:
        x = u[mask & (u.method == m)]
        rows.append(dict(group=gname, method=m, n_students=len(x), n_presentations=x.presentation.nunique(),
                         user_coverage=x.has_rec.mean(), NDCG=x.NDCG.mean(), P=x.P.mean(), Hit=x.Hit.mean(),
                         mean_list_len=x.n_rec.mean()))
pd.DataFrame(rows).to_csv(f"{D}/task2_subgroups_c60_k10.csv", index=False)

# (c) catalog coverage + diversity
cd = pd.read_csv(f"{D}/catalog_diversity_per_presentation.csv")
cd.groupby("method")[["catalog_coverage", "mean_distinct_types", "mean_distinct_superclasses", "n_types_in_catalog"]].mean() \
  .loc[[FW, FAIR, "popularity_success", "item_knn_success", "abl_no_hierarchy", "popularity_all"]].to_csv(f"{D}/task2_catalog_diversity_c60_k10.csv")
# (d) rules
rc = pd.read_csv(f"{D}/rule_counts.csv")
rc.describe().T[["mean", "min", "max"]].to_csv(f"{D}/task2_rule_counts_summary.csv")

# ---------------- Presentation-level statistics ----------------
M7 = ["popularity_all", "item_knn_all", "plain_arm_all", "popularity_success", "item_knn_success", FAIR, FW]
g = pm[(pm.cutoff == 60) & (pm.K == 10) & pm.method.isin(M7)]
rng = np.random.default_rng(42)
P = sorted(g.presentation.unique()); idx = rng.integers(0, len(P), size=(10000, len(P)))
fw = g[g.method == FW].set_index("presentation").loc[P]
rows = []
for m in M7:
    x = g[g.method == m].set_index("presentation").loc[P]
    r = dict(method=m)
    for k in ["NDCG", "P", "R", "Hit", "has_rec"]:
        v = x[k].to_numpy(); bs = v[idx].mean(1)
        r[k] = v.mean(); r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = np.percentile(bs, [2.5, 97.5])
    d = fw.NDCG.to_numpy() - x.NDCG.to_numpy(); bs = d[idx].mean(1)
    r["NDCG_diff_fw_minus_m"] = d.mean(); r["diff_ci_lo"], r["diff_ci_hi"] = np.percentile(bs, [2.5, 97.5])
    r["fw_wins"] = int((d > 1e-12).sum()); r["fw_losses"] = int((d < -1e-12).sum())
    r["p_wilcoxon"] = wil(fw.NDCG, x.NDCG) if m != FW else np.nan
    rows.append(r)
t3 = pd.DataFrame(rows)
mask = t3.method != FW
t3.loc[mask, "p_holm"] = holm(t3.loc[mask, "p_wilcoxon"].to_numpy())
t3.to_csv(f"{D}/task3_presentation_level_c60_k10.csv", index=False)

try:
    import statsmodels.formula.api as smf
    ud = R[(R.cutoff == 60) & (R.K == 10) & R.method.isin(M7)].copy()
    ud["method"] = pd.Categorical(ud.method, categories=[FW] + [m for m in M7 if m != FW])
    fit = smf.mixedlm("NDCG ~ C(method)", ud, groups=ud["presentation"]).fit(reml=True)
    ct = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues}).drop(index=["Group Var"], errors="ignore")
    ct.to_csv(f"{D}/task3_mixedlm_c60_k10.csv")
except Exception as e:
    print("mixedlm failed", e)

# ---------------- Availability of the recommended resources ----------------
av = pd.read_csv(f"{D}/availability_per_presentation.csv")
a = av.groupby("method")[["n_slots", "n_available", "n_with_week", "n_week_after_cutoff", "n_unavailable_and_week_after"]].sum()
a["share_available_pooled"] = a.n_available / a.n_slots
a["share_with_week"] = a.n_with_week / a.n_slots
a["share_week_after_cutoff_of_all"] = a.n_week_after_cutoff / a.n_slots
a["share_week_after_cutoff_of_dated"] = a.n_week_after_cutoff / a.n_with_week
av["sa"] = av.n_available / av.n_slots
a["share_available_mean_over_pres"] = av.groupby("method").sa.mean()
a.to_csv(f"{D}/task4_availability_c60_k10.csv")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for f in ["task1_framework_vs_fair_arm", "task2_ablation_c60_k10", "task2_generalised_share_c60", "task2_subgroups_c60_k10",
          "task2_catalog_diversity_c60_k10", "task2_rule_counts_summary", "task3_presentation_level_c60_k10",
          "task3_mixedlm_c60_k10", "task4_availability_c60_k10"]:
    print("\n==", f); print(pd.read_csv(f"{D}/{f}.csv").round(4).to_string())
