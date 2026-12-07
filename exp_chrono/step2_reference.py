"""Step 2 reference: the paper's within-presentation protocol on the LATER presentation of each
chronological pair (random 80/20 split, seed 42, train = other students' full histories,
success filter from final results), restricted to the SAME aligned items and evaluated on the
SAME students as the 'paper_test_students' rows of step2_chrono_per_pair.csv."""
import numpy as np, pandas as pd
from common import *

MAP = pd.read_csv("./exp_chrono/alignment_map_fingerprint.csv")
KIND = pd.read_csv("./exp_chrono/alignment_quality_fingerprint.csv").set_index(["module", "train", "test"]).kind
rows = []
for m, pa, pb in MAP[["module", "train", "test"]].drop_duplicates().itertuples(index=False):
    aligned = set(MAP[(MAP.module == m) & (MAP.train == pa) & (MAP.test == pb)].site_test)
    B = load(f"{m}_{pb}")
    types, week = site_types(f"{m}_{pb}")
    for d in (30, 60, 90):
        sp = op.build_split(B, "site", d, 0.2, "all", 5, 42)
        dd = B[B.site.isin(sp.item_universe)]
        # all 20% test students (build_split keeps only those with input & truth at site level)
        inp, tru = {}, {}
        rng_ids = set(sp.test_input)
        for s, g in dd[dd.sid.isin(rng_ids)].groupby("sid"):
            f = g.groupby("site").first_day.min()
            bi, ai = set(f[f <= d].index) & aligned, (set(f[f > d].index) & aligned) - set(f[f <= d].index)
            if bi and ai:
                inp[s], tru[s] = bi, ai
        res = dd.drop_duplicates("sid").set_index("sid").final_result
        tr_all = {s: t & aligned for s, t in sp.train.items() if t & aligned}
        tr_suc = {s: t for s, t in tr_all.items() if res[s] in op.SUCCESS}
        meth = {"popularity_prior_all": pop_recs(tr_all, inp),
                "popularity_prior_success": pop_recs(tr_suc, inp),
                "plain_arm_prior_all_lift1.2": arm_recs(semrec.mine_pairs(tr_all, SUP, CONF, 1.2), inp),
                "plain_arm_prior_success_nolift": arm_recs(semrec.mine_pairs(tr_suc, SUP, CONF, 0.0), inp),
                "item_knn_prior_success": knn_recs(tr_suc, inp, aligned),
                "semantic_prior_success_nolift": sem_recs(tr_suc, inp, types, week, d)}
        for name, r in meth.items():
            q = metrics(r, tru)
            rows.append(dict(module=m, train=pa, test=pb, kind=KIND[(m, pa, pb)], cutoff=d, method=name,
                             eval_students="paper_test_students", P=q.P.mean(), R=q.R.mean(), NDCG=q.NDCG.mean(),
                             Hit=q.Hit.mean(), user_coverage=q.has_rec.mean(), n_test=len(q)))
    print(m, pa, pb, flush=True)
R = pd.DataFrame(rows)
R.to_csv("./exp_chrono/step2_within_reference_per_pair.csv", index=False)
C2 = pd.read_csv("./exp_chrono/step2_chrono_per_pair.csv")
C2 = C2[C2.eval_students == "paper_test_students"]
key = ["module", "train", "test", "kind", "cutoff", "method"]
J = C2.merge(R, on=key, suffixes=("_chrono", "_within"))
assert (J.n_test_chrono == J.n_test_within).all(), "test students differ"
cmp = J.groupby(["kind", "cutoff", "method"])[["NDCG_chrono", "NDCG_within", "P_chrono", "P_within", "R_chrono", "R_within",
                                                "Hit_chrono", "Hit_within", "user_coverage_chrono", "user_coverage_within"]].mean().reset_index()
cmp["dNDCG"] = cmp.NDCG_chrono - cmp.NDCG_within
cmp.to_csv("./exp_chrono/step2_chrono_vs_within.csv", index=False)
print(cmp.round(3).to_string())
