"""Statistical analysis of RQ3 from students_all_raw.csv.gz (made by run_validity.py)."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
raw = pd.read_csv(f"{HERE}/students_all_raw.csv.gz")

# Main sample: drop students unregistered on/before cutoff day.
raw["log_clicks_pre"] = np.log1p(raw.clicks_pre)
for c in ["highest_education", "imd_band", "age_band"]:
    raw[c] = raw[c].fillna("missing")
raw["prev_attempts"] = raw.num_of_prev_attempts.clip(upper=2)
raw["log_credits"] = np.log(raw.studied_credits)

SAMPLES = {
    "main_excl_unreg_before_cutoff": raw[raw.unreg_before_cutoff == 0],
    "sens_excl_all_withdrawn": raw[(raw.unreg_before_cutoff == 0) & (raw.withdrew == 0)],
}
COV = "log_clicks_pre + n_items_pre + C(presentation)"
DEMO = " + C(highest_education) + C(imd_band) + C(age_band) + C(prev_attempts) + log_credits"

# Save the per-student table in a flat layout (main sample + flags)
cols = ["presentation", "sid", "rule_source", "n_applicable", "n_followed", "adherence",
        "clicks_pre", "n_items_pre", "final_result", "withdrew", "success",
        "unreg_before_cutoff", "mean_score_post", "item_adherence", "general_uptake",
        "highest_education", "imd_band", "age_band", "num_of_prev_attempts", "studied_credits"]
raw[cols].to_csv(f"{HERE}/students.csv.gz", index=False)


def logit_or(d, formula, term="adherence"):
    m = smf.logit(formula, data=d).fit(disp=0, cov_type="HC1", maxiter=200)
    b, se = m.params[term], m.bse[term]
    return dict(n=int(m.nobs), events=int(d[formula.split("~")[0].strip()].sum()),
                OR=np.exp(b), CI_low=np.exp(b - 1.96 * se), CI_high=np.exp(b + 1.96 * se),
                p=m.pvalues[term], coef=b, se=se, pseudo_R2=m.prsquared)


reg_rows = []
for sname, d0 in SAMPLES.items():
    for src in ["success", "all"]:
        d = d0[d0.rule_source == src]
        specs = {
            "unadjusted": "success ~ adherence",
            "engagement+FE": f"success ~ adherence + {COV}",
            "engagement+FE+demographics (primary)": f"success ~ adherence + {COV}{DEMO}",
            "primary + general_uptake (specificity)": f"success ~ adherence + general_uptake + {COV}{DEMO}",
        }
        if sname.startswith("main"):
            specs["outcome=withdrawn, primary covariates"] = f"withdrew ~ adherence + {COV}{DEMO}"
        for label, f in specs.items():
            r = logit_or(d, f)
            reg_rows.append(dict(sample=sname, rule_source=src, model=label, outcome=f.split("~")[0].strip(), **r))
        # Mean post-cutoff assessment score (OLS, students with >=1 scored assessment)
        ds = d.dropna(subset=["mean_score_post"])
        m = smf.ols(f"mean_score_post ~ adherence + {COV}{DEMO}", data=ds).fit(cov_type="HC1")
        reg_rows.append(dict(sample=sname, rule_source=src, model="OLS mean score after cutoff, primary covariates",
                             outcome="mean_score_post", n=int(m.nobs), coef=m.params["adherence"],
                             se=m.bse["adherence"], CI_low=m.conf_int().loc["adherence", 0],
                             CI_high=m.conf_int().loc["adherence", 1], p=m.pvalues["adherence"]))
reg = pd.DataFrame(reg_rows)
reg.to_csv(f"{HERE}/regression_adherence.csv", index=False)

# 'success' vs 'all' rules: stacked model on students who have applicable rules
# under BOTH sources, adherence z-scored within source, interaction term,
# SEs clustered by student.
cmp_rows = []
for sname, d0 in SAMPLES.items():
    both = d0.groupby("sid").rule_source.nunique()
    d = d0[d0.sid.isin(both[both == 2].index)].copy()
    d["adh_z"] = d.groupby("rule_source").adherence.transform(lambda x: (x - x.mean()) / x.std())
    d["is_success_src"] = (d.rule_source == "success").astype(int)
    f = (f"success ~ adh_z * is_success_src + ({COV}{DEMO})")
    m = smf.logit(f, data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.sid)[0]}, maxiter=200)
    for term in ["adh_z", "adh_z:is_success_src"]:
        b, se = m.params[term], m.bse[term]
        cmp_rows.append(dict(sample=sname, n_students=d.sid.nunique(), term=term,
                             OR_per_SD=np.exp(b), CI_low=np.exp(b - 1.96 * se),
                             CI_high=np.exp(b + 1.96 * se), p=m.pvalues[term]))
    # also separate per-SD ORs on the common students
    for src in ["success", "all"]:
        ds = d[d.rule_source == src]
        r = logit_or(ds, f"success ~ adh_z + {COV}{DEMO}", term="adh_z")
        cmp_rows.append(dict(sample=sname, n_students=r["n"], term=f"adh_z ({src} rules only)",
                             OR_per_SD=r["OR"], CI_low=r["CI_low"], CI_high=r["CI_high"], p=r["p"]))
    cmp_rows.append(dict(sample=sname, term="corr(adherence_success, adherence_all)",
                         OR_per_SD=d.pivot(index="sid", columns="rule_source", values="adherence").corr().iloc[0, 1]))
pd.DataFrame(cmp_rows).to_csv(f"{HERE}/compare_rule_sources.csv", index=False)

# Terciles of adherence, assigned within presentation by percentile rank (ties averaged).
terc_rows, terc_plot = [], []
for sname, d0 in SAMPLES.items():
    for src in ["success", "all"]:
        d = d0[d0.rule_source == src].copy()
        pr = d.groupby("presentation").adherence.rank(pct=True, method="average")
        d["tercile"] = pd.cut(pr, [0, 1 / 3, 2 / 3, 1.0], labels=["T1_low", "T2_mid", "T3_high"])
        for t, g in d.groupby("tercile", observed=True):
            terc_rows.append(dict(sample=sname, rule_source=src, tercile=t, n=len(g),
                                  adherence_mean=g.adherence.mean(), success_rate=g.success.mean(),
                                  withdrawal_rate=g.withdrew.mean(),
                                  clicks_pre_median=g.clicks_pre.median()))
        tb = d[d.tercile.isin(["T1_low", "T3_high"])]
        ct = pd.crosstab(tb.tercile, tb.success)
        chi2, p, _, _ = chi2_contingency(ct, correction=False)
        n = ct.values.sum()
        a_, b_ = ct.loc["T3_high", 1], ct.loc["T3_high", 0]
        c_, d_ = ct.loc["T1_low", 1], ct.loc["T1_low", 0]
        terc_rows.append(dict(sample=sname, rule_source=src, tercile="T3 vs T1",
                              n=n, risk_difference=a_ / (a_ + b_) - c_ / (c_ + d_),
                              odds_ratio=(a_ * d_) / (b_ * c_), chi2=chi2, p=p,
                              cramers_v=np.sqrt(chi2 / n)))
terc = pd.DataFrame(terc_rows)
terc.to_csv(f"{HERE}/tercile_success.csv", index=False)

# Per-presentation summary (main sample) incl. per-presentation adjusted OR where estimable
rules = pd.read_csv(f"{HERE}/rules_per_presentation.csv")
pp = []
for (pres, src), d in SAMPLES["main_excl_unreg_before_cutoff"].groupby(["presentation", "rule_source"]):
    row = dict(presentation=pres, rule_source=src, n_students=len(d),
               n_success=int(d.success.sum()), mean_applicable=d.n_applicable.mean(),
               mean_adherence=d.adherence.mean(), success_rate=d.success.mean(),
               spearman_adh_success=d[["adherence", "success"]].corr("spearman").iloc[0, 1])
    try:
        r = logit_or(d, "success ~ adherence + log_clicks_pre + n_items_pre")
        row.update(adj_OR=r["OR"], CI_low=r["CI_low"], CI_high=r["CI_high"], p=r["p"])
    except Exception as e:  # separation / too few events
        row.update(adj_OR=np.nan, note=str(e)[:60])
    pp.append(row)
pp = pd.DataFrame(pp).merge(rules, on=["presentation", "rule_source"], how="right")
pp.to_csv(f"{HERE}/per_presentation_summary.csv", index=False)

# Figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
colors = {"success": "#1b6ca8", "all": "#e08a1e"}
for ax, (sname, title) in zip(axes, [("main_excl_unreg_before_cutoff", "Excl. unregistered before day 60"),
                                     ("sens_excl_all_withdrawn", "Excl. all withdrawn (Pass/Dist vs Fail)")]):
    t = terc[(terc["sample"] == sname) & terc.tercile.str.startswith("T") & (terc.tercile != "T3 vs T1")]
    x = np.arange(3)
    for k, src in enumerate(["success", "all"]):
        s = t[t.rule_source == src]
        ax.bar(x + (k - 0.5) * 0.38, s.success_rate * 100, 0.36, color=colors[src],
               label=f"rules from {'successful' if src == 'success' else 'all'} students")
        for xi, v in zip(x, s.success_rate * 100):
            ax.text(xi + (k - 0.5) * 0.38, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["Low", "Middle", "High"])
    ax.set_xlabel("Adherence tercile (within presentation)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Success rate (%)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[0].set_ylim(0, 105)
fig.tight_layout()
fig.savefig(f"{HERE}/adherence_tercile_success.png", dpi=200)

pd.set_option("display.width", 250)
print(reg.round(4).to_string())
print(pd.read_csv(f"{HERE}/compare_rule_sources.csv").round(4).to_string())
print(terc.round(4).to_string())
print(pp.round(3).to_string())
for s, d in SAMPLES.items():
    print(s, d.groupby("rule_source").sid.nunique().to_dict(), "unique students", d.sid.nunique())
