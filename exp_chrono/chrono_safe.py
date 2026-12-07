"""Chronological evaluation with a CUTOFF-SAFE alignment.
The retrospective alignment (align2.py) profiles the resources of the later presentation with its
whole history. Here, for a cutoff day d, both presentations are profiled with the interactions
up to day d only (the later presentation's information that exists at recommendation time):
  * CDF of first-use week over weekly bins -5..d//7   (EMD in weeks)
  * logit share of the students who used the resource by day d
(the click term of the retrospective fingerprint is dropped, since the cached clicks are totals
over the whole presentation). Same matching rule as align2.py: Hungarian within activity type,
mutual nearest neighbour, ratio test 0.8, cost <= 2. Resources that nobody (>= 5 students) used
by day d cannot be aligned; this is the price of the cutoff-safe mapping.
For each pair and cutoff, the chronological evaluation and the matched within-presentation
reference (paper's 20% test students, same aligned items) are recomputed with this mapping.
Repeated students (same id_student in the earlier presentation) are reported and excluded in a
sensitivity row.
"""
import time, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from common import *
from align2 import cousage_consistency

KIND = pd.read_csv("./exp_chrono/alignment_quality_fingerprint.csv").set_index(["module", "train", "test"]).kind
PAIRS = list(KIND.index)
RATIO, MAXC = 0.8, 2.0


def items_filtered(df):
    cnt = df.groupby("site").sid.nunique()
    return df[df.site.isin(cnt[cnt >= 5].index)]


def fp_safe(df, d):
    x = df[df.first_day <= d]
    n = x.sid.nunique()
    cnt = x.groupby("site").sid.nunique()
    x = x[x.site.isin(cnt[cnt >= 5].index)]
    bins = np.arange(-5, d // 7 + 1)
    wk = np.clip(x.first_day // 7, -5, d // 7)
    H = pd.crosstab(x.site, wk).reindex(columns=bins, fill_value=0)
    cdf = (H.cumsum(axis=1).T / H.sum(axis=1)).T
    g = x.groupby("site").agg(share=("sid", "nunique"), at=("activity_type", "first"))
    g["share"] = (g.share / n).clip(1e-3, 1 - 1e-3)
    g["logit"] = np.log(g.share / (1 - g.share))
    users = x.groupby("site").sid.apply(set)
    return g, cdf.loc[g.index], users, n


def match(ga, ca, gb, cb):
    acc = {}
    for t in sorted(set(ga["at"]) & set(gb["at"])):
        ia, ib = ga.index[ga["at"] == t], gb.index[gb["at"] == t]
        M = np.abs(ca.loc[ia].to_numpy()[:, None, :] - cb.loc[ib].to_numpy()[None, :, :]).sum(-1) + \
            np.abs(ga.loc[ia].logit.to_numpy()[:, None] - gb.loc[ib].logit.to_numpy()[None, :])
        r, c = linear_sum_assignment(M)
        for i, j in zip(r, c):
            row, col = np.sort(M[i]), np.sort(M[:, j])
            mutual = M[i].argmin() == j and M[:, j].argmin() == i
            ok = (len(row) < 2 or row[0] <= RATIO * row[1]) and (len(col) < 2 or col[0] <= RATIO * col[1])
            if mutual and ok and M[i, j] <= MAXC:
                acc[ia[i]] = ib[j]
    return acc


def methods(tr_all, tr_suc, inp, aligned, types, week, d):
    return {"popularity_prior_all": pop_recs(tr_all, inp),
            "popularity_prior_success": pop_recs(tr_suc, inp),
            "plain_arm_prior_all_lift1.2": arm_recs(semrec.mine_pairs(tr_all, SUP, CONF, 1.2), inp),
            "plain_arm_prior_success_nolift": arm_recs(semrec.mine_pairs(tr_suc, SUP, CONF, 0.0), inp),
            "item_knn_prior_success": knn_recs(tr_suc, inp, aligned),
            "semantic_prior_success_nolift": sem_recs(tr_suc, inp, types, week, d)}


rows, qual = [], []
t0 = time.time()
rng = np.random.default_rng(0)
for (m, pa, pb) in PAIRS:
    Afull, Bfull = load(f"{m}_{pa}"), load(f"{m}_{pb}")
    A, B = items_filtered(Afull), items_filtered(Bfull)
    types, week = site_types(f"{m}_{pb}")
    prev_ids = set(Afull.id_student)
    for d in (30, 60, 90):
        ga, ca, ua, na = fp_safe(Afull, d)
        gb, cb, ub, nb = fp_safe(Bfull, d)
        mp = match(ga, ca, gb, cb)
        aligned = set(mp.values())
        rho = cousage_consistency(mp, ua, na, ub, nb)
        rho_r = np.nanmean([cousage_consistency(mp, ua, na, ub, nb, rng, ga, gb) for _ in range(10)])
        # ---- chronological: train on A (completed), full histories mapped to B ids
        Am = A[A.site.isin(mp)].assign(site=lambda x: x.site.map(mp))
        tr_all = {s: set(g.site) for s, g in Am.groupby("sid")}
        res = Am.drop_duplicates("sid").set_index("sid").final_result
        tr_suc = {s: t for s, t in tr_all.items() if res[s] in op.SUCCESS}
        sp = op.build_split(B, "site", d, 0.2, "all", 5, 42)
        paper_test = set(sp.test_input)
        dd = B[B.site.isin(sp.item_universe)]
        inp, tru, nt, nta = {}, {}, 0, 0
        for s, g in dd[dd.sid.isin(paper_test)].groupby("sid"):
            f = g.groupby("site").first_day.min()
            b, a = set(f[f <= d].index), set(f[f > d].index)
            nt += len(a); nta += len(a & aligned)
            bi, ai = b & aligned, (a & aligned) - b
            if bi and ai:
                inp[s], tru[s] = bi, ai
        sid2stu = dd.drop_duplicates("sid").set_index("sid").id_student
        repeat = {s for s in inp if sid2stu[s] in prev_ids}
        # ---- within reference on B with the same aligned items and test students
        resB = dd.drop_duplicates("sid").set_index("sid").final_result
        wtr_all = {s: t & aligned for s, t in sp.train.items() if t & aligned}
        wtr_suc = {s: t for s, t in wtr_all.items() if resB[s] in op.SUCCESS}
        for proto, (ta, ts) in (("chronological", (tr_all, tr_suc)), ("within", (wtr_all, wtr_suc))):
            for name, r in methods(ta, ts, inp, aligned, types, week, d).items():
                q = metrics(r, tru)
                for sub, qq in (("paper_test_students", q), ("excluding_repeated_students", q[~q.index.isin(repeat)])):
                    rows.append(dict(module=m, train=pa, test=pb, kind=KIND[(m, pa, pb)], cutoff=d, protocol=proto,
                                     method=name, eval_students=sub, NDCG=qq.NDCG.mean(), P=qq.P.mean(),
                                     Hit=qq.Hit.mean(), n_test=len(qq)))
        qual.append(dict(module=m, train=pa, test=pb, kind=KIND[(m, pa, pb)], cutoff=d, n_aligned=len(aligned),
                         n_res_test=B.site.nunique(), share_res_aligned=len(aligned) / B.site.nunique(),
                         share_truth_aligned=nta / max(nt, 1), n_test=len(inp), n_repeated=len(repeat),
                         cousage_rho=rho, cousage_rho_random=rho_r))
        print(qual[-1], f"{time.time() - t0:.0f}s", flush=True)

R = pd.DataFrame(rows); Q = pd.DataFrame(qual)
R.to_csv("./exp_chrono/chrono_safe_per_pair.csv", index=False)
Q.to_csv("./exp_chrono/chrono_safe_alignment.csv", index=False)
P = R.pivot_table(index=["kind", "cutoff", "method", "eval_students", "module", "train", "test"],
                  columns="protocol", values="NDCG").reset_index()
P["dNDCG"] = P.chronological - P.within
S = P.groupby(["kind", "cutoff", "eval_students", "method"])[["chronological", "within", "dNDCG"]].mean().reset_index()
S.to_csv("./exp_chrono/chrono_safe_summary.csv", index=False)
print(Q.groupby(["kind", "cutoff"])[["share_res_aligned", "share_truth_aligned", "cousage_rho", "cousage_rho_random", "n_test", "n_repeated"]].mean().round(3))
print(S[S.eval_students == "paper_test_students"].round(3).to_string())
